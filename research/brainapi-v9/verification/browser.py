"""Offline inspection for self-contained, untrusted page and slide prototypes.

Only run this on a host where sandboxed Chromium is available. The process
boundary limits hangs. Geometry and generic input probes cannot establish
correct business rules or replace a human review.
"""

import base64
import io
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

TIME_LIMIT = 25
MAX_INPUT = 2_000_000

# Use actual text fragments, not the bounding rectangles of arbitrary panels.
# A rotated label, decorative glyph or custom effect may warrant human review.
MEASURE = r"""root => {
 const bounds=root.getBoundingClientRect(), deck=root !== document.body;
 const clip=[], collisions=[], visible=[];
 const walk=document.createTreeWalker(root,NodeFilter.SHOW_TEXT);
 const text=node=>node.textContent.trim().replace(/\s+/g,' ').slice(0,58);
 let node,steps=0;
 while((node=walk.nextNode()) && ++steps<3000 && visible.length<650) {
   const parent=node.parentElement, s=text(node);
   if(!s || !parent || parent.closest('script,style,svg,noscript,option,template')) continue;
   const computed=getComputedStyle(parent);
   if(computed.visibility==='hidden' || Number(computed.opacity)===0)continue;
   const range=document.createRange(), full=node.textContent;
   range.setStart(node,full.length-full.trimStart().length);
   range.setEnd(node,full.trimEnd().length);
   const boxes=Array.from(range.getClientRects()).slice(0,80);
   if(!boxes.length)continue;
   let left=deck?bounds.left:0,right=deck?bounds.right:innerWidth;
   let top=deck?bounds.top:-Infinity, bottom=deck?bounds.bottom:Infinity;
   let hidden=false;
   for(let p=parent;p&&p!==root;p=p.parentElement){
     const style=getComputedStyle(p), r=p.getBoundingClientRect();
     if(style.opacity==='0'||style.visibility==='hidden'||(r.width<=1&&r.height<=1&&style.overflow==='hidden')) {hidden=true;break;}
     if(['hidden','clip'].includes(style.overflowX)) {left=Math.max(left,r.left);right=Math.min(right,r.right)}
     if(['hidden','clip'].includes(style.overflowY)) {top=Math.max(top,r.top);bottom=Math.min(bottom,r.bottom)}
   }
   if(hidden)continue;
   for(const r of boxes){
     if(r.width<2||r.height<3)continue;
     const gaps=[left-r.left,r.right-right,top-r.top,r.bottom-bottom];
     const amount=Math.max(...gaps);
     if(amount>3&&clip.length<8)clip.push(s+' ('+Math.ceil(amount)+'px '+['left','right','top','bottom'][gaps.indexOf(amount)]+')');
     if(collisions.length<6)for(const o of visible){
       if(o.node===node)continue;
       const w=Math.min(r.right,o.r.right)-Math.max(r.left,o.r.left);
       const h=Math.min(r.bottom,o.r.bottom)-Math.max(r.top,o.r.top);
       if(w>4&&h>Math.max(3,.32*Math.min(r.height,o.r.height))&&w*h>.17*Math.min(r.width*r.height,o.r.width*o.r.height)){
         collisions.push(o.s+' / '+s); break;
       }
     }
     visible.push({node,s,r});
   }
 }
 const doc=document.documentElement;
 return {width:Math.round(bounds.width),height:Math.round(bounds.height),
    x:Math.max(0,deck?root.scrollWidth-root.clientWidth:doc.scrollWidth-innerWidth),
    y:deck?Math.max(0,root.scrollHeight-root.clientHeight):0,
    clip:[...new Set(clip)].slice(0,2),overlap:[...new Set(collisions)].slice(0,2),
    content:root.innerText.trim().replace(/\s+/g,' ').slice(0,105),fragmentCount:visible.length};
}"""

SMOKE = r"""async () => {
 const interactive=[...document.querySelectorAll('input[type="number"],select,input[type="checkbox"],button')].filter(e=>e.getClientRects().length&&!e.disabled);
 const observed=[];
 for(const type of ['SELECT','INPUT','BUTTON']){
   if(observed.length>=2)break;
   const el=interactive.find(e=>e.tagName===type && e.isConnected);
   if(!el)continue;
   const before=document.body.innerText;
   if(type==='SELECT'){
     const idx=[...el.options].findIndex(x=>!x.selected&&!x.disabled);
     if(idx<0)continue;
     el.selectedIndex=idx;
   } else if(el.type==='number'){
     try{if(el.max!==''&&+el.value>=+el.max)el.stepDown();else el.stepUp()}catch{continue}
   }else{
     if(type==='BUTTON'&&el.form&&el.type==='submit')continue;
     el.click();
   }
   if(type==='SELECT'||el.type==='number'){
     el.dispatchEvent(new Event('input',{bubbles:true}));
     el.dispatchEvent(new Event('change',{bubbles:true}));
   }
   await new Promise(resolve=>setTimeout(resolve,65));
   const label=el.id||el.name||el.innerText||el.type;
   observed.push(String(label).slice(0,30)+(before===document.body.innerText?' (same text)':' (text changed)'));
 }
 return {observed, controls:interactive.length, overflow:Math.max(0,document.documentElement.scrollWidth-innerWidth)};
}"""


def _issue(code, detail, severity="error"):
    return {"code": code, "detail": " ".join(str(detail).split())[:250], "severity": severity}


def _render(domain, html, material):
    from PIL import Image
    from playwright.sync_api import sync_playwright

    deck = domain == "presentation"
    sheet = Image.new("RGB", (1800, 1020) if deck else (1680, 900), "#d0d5da")
    issues = []
    evidence = []

    def add(code, text, level="error"):
        issue = _issue(code, text, level)
        if issue not in issues:
            issues.append(issue)

    def place(data, index):
        img = Image.open(io.BytesIO(data)).convert("RGB")
        if deck:
            img.thumbnail((896, 504), Image.Resampling.LANCZOS)
            sheet.paste(img, ((index % 2) * 904, (index // 2) * 516))
        else:
            sheet.paste(img, ((1290 if index else 0), 0))

    def analyze(where, element):
        v = element.evaluate(MEASURE)
        if deck:
            if abs(v["width"] - 1280) > 1 or abs(v["height"] - 720) > 1:
                add(
                    "slide_size",
                    f"{where} measures {v['width']} × {v['height']} px. Expected 1280 × 720.",
                )
            if max(v["x"], v["y"]) > 1:
                add(
                    "slide_overflow",
                    f"{where} exceeds content box by {v['x']}px horizontally and {v['y']}px vertically. Check spacing and decorative shapes.",
                )
        elif v["x"] > 1:
            add("page_overflow", f"{where} has {v['x']}px horizontal page overflow.")
        if v["clip"]:
            add("text_clipped", where + " text crosses a boundary near " + ", ".join(v["clip"]))
        if v["overlap"]:
            add(
                "text_overlap",
                where + " possible text collision near " + " and ".join(v["overlap"]),
                "warning",
            )
        if not v["fragmentCount"] and not v["content"]:
            add("empty_text", where + " has no readable text. Inspect the capture.", "warning")
        evidence.append(where + " opening text " + v["content"])

    policy = (
        "default-src 'none'; script-src "
        + ("'none'" if deck else "'unsafe-inline'")
        + "; style-src 'unsafe-inline'; img-src data:; font-src data:; connect-src 'none'; "
        "frame-src 'none'; worker-src 'none'; object-src 'none'; form-action 'none'; base-uri 'none'"
    )
    html = re.sub(r"^\s*<!doctype[^>]*>", "", html, flags=re.IGNORECASE)
    doc = (
        '<!doctype html><meta http-equiv="Content-Security-Policy" content="' + policy + '">' + html
    )
    if deck and re.search(r"<script\b", html, re.IGNORECASE):
        add("script_in_slides", "Slides must be static. Remove scripts.")
    hooks = list(dict.fromkeys(re.findall(r"(?<![\w/])#([A-Za-z_][\w-]{0,60})(?![\w-])", material)))
    hooks = [
        x for x in hooks if not re.fullmatch(r"[a-fA-F0-9]{3,4}|[a-fA-F0-9]{6}|[a-fA-F0-9]{8}", x)
    ][:50]
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel="chrome", headless=True, chromium_sandbox=True, timeout=7000
        )
        try:
            for i, (w, h) in enumerate([(1280, 720)] if deck else [(1280, 900), (390, 900)]):
                cx = browser.new_context(
                    viewport={"width": w, "height": h},
                    offline=True,
                    accept_downloads=False,
                    service_workers="block",
                    permissions=[],
                    device_scale_factor=1,
                )
                try:
                    cx.route("**/*", lambda route: route.abort())
                    page = cx.new_page()
                    page.set_default_timeout(2200)
                    page.on("popup", lambda tab: tab.close())
                    page.on(
                        "pageerror", lambda e, w=w: add("script_error", f"{w}px browser error {e}")
                    )
                    page.set_content(doc, wait_until="domcontentloaded", timeout=3400)
                    page.add_style_tag(
                        content="*,*:before,*:after{animation-duration:0s!important;transition:none!important;caret-color:transparent!important;scroll-behavior:auto!important}"
                    )
                    page.wait_for_timeout(150)
                    if deck:
                        slides = page.locator("body > section.slide")
                        if slides.count() != 4:
                            add(
                                "slide_count",
                                f"Found {slides.count()} top-level section.slide elements. Expected four.",
                            )
                        if not slides.count():
                            slides = page.locator("section.slide, body > section, body > .slide")
                        for k in range(min(4, slides.count())):
                            elem = slides.nth(k)
                            if not elem.is_visible():
                                add("hidden_slide", f"Slide {k + 1} is hidden or empty.")
                                continue
                            analyze("Slide " + str(k + 1), elem)
                            rect = elem.bounding_box()
                            if rect and rect["width"] <= 3000 and rect["height"] <= 2000:
                                place(elem.screenshot(type="png", animations="disabled"), k)
                        if not slides.count():
                            place(page.screenshot(type="png"), 0)
                    else:
                        label = f"{w}px viewport"
                        place(page.screenshot(type="png", animations="disabled"), i)
                        analyze(label, page.locator("body"))
                        if not i and hooks:
                            counts = page.evaluate(
                                "ids=>ids.map(id=>document.querySelectorAll('#'+CSS.escape(id)).length)",
                                hooks,
                            )
                            for key, n in zip(hooks, counts):
                                if n != 1:
                                    add(
                                        "missing_id" if n == 0 else "duplicate_id",
                                        f"Attachment references #{key}. Found {n} elements with this ID.",
                                    )
                        smoke = page.evaluate(SMOKE)
                        evidence.append(
                            f"{w}px, {smoke['controls']} enabled controls. Sampled "
                            + (", ".join(smoke["observed"]) or "none")
                        )
                        if smoke["overflow"] > 1:
                            add(
                                "page_overflow",
                                f"{label} overflow after editing controls by {smoke['overflow']}px.",
                            )
                finally:
                    cx.close()
        finally:
            browser.close()
    out = io.BytesIO()
    sheet.save(out, "JPEG", quality=86, subsampling=0)
    return {"issues": issues, "evidence": " | ".join(evidence)[:1200]}, out.getvalue()


def inspect_html(domain, html, material, target):
    """Emit a JPEG contact sheet and diagnostics. Fail closed on browser errors."""
    if domain not in ("frontend", "presentation"):
        raise ValueError("unsupported medium")
    if not isinstance(html, str) or not isinstance(material, str):
        raise TypeError("expected strings")
    target = Path(target)
    target.parent.mkdir(exist_ok=True, parents=True)
    if len(html) > MAX_INPUT:
        raise ValueError("document too large")
    proc = subprocess.Popen(
        [sys.executable, "-B", str(Path(__file__).resolve())],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    fail = None
    try:
        raw, _ = proc.communicate(json.dumps([domain, html, material]).encode(), timeout=TIME_LIMIT)
        if proc.returncode:
            fail = "Offline browser could not inspect the document."
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        # Reap the terminated worker and close all three pipes, even if a
        # browser descendant holds a descriptor until the OS tears it down.
        proc.wait(timeout=2)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                stream.close()
        fail = "Offline browser exceeded the inspection time limit."
    if fail:
        from PIL import Image

        Image.new("RGB", (300, 180), "#ddd").save(target, "JPEG")
        return {
            "issues": [_issue("browser_unavailable", fail)],
            "evidence": "Inspection incomplete. Placeholder capture.",
        }
    report, jpeg = json.loads(raw)
    target.write_bytes(base64.b64decode(jpeg))
    return report


if __name__ == "__main__":
    report, jpeg = _render(*json.load(sys.stdin))
    print(json.dumps([report, base64.b64encode(jpeg).decode()]))
