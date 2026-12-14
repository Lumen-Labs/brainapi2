# Security Policy

## Reporting a vulnerability

**Please do not open a public issue, pull request or discussion for a suspected security vulnerability.**

Report it privately through GitHub Security Advisories:

1. Go to the **Security** tab of this repository (https://github.com/Lumen-Labs/brainapi2/security/advisories/new).
2. Choose **Report a vulnerability**.
3. Describe the problem.

If you cannot use GitHub Security Advisories, write to contact@brain-api.dev.

Please include:

- the affected route, file, configuration or version;
- steps to reproduce, or a proof of concept;
- the impact you expect (for example data exposure across brains, authentication bypass, remote code execution);
- any suggested fix.

Please do **not** include real credentials, personal data or customer data in a report. If you found a secret that was committed by mistake, say where it is and we will rotate it.

## What to expect

These are targets, not guarantees.

| Step | Target |
| --- | --- |
| Acknowledge your report | Within 72 hours |
| Public advisory and credit | After a fix is available, coordinated with you |

We will keep you updated, credit you in the advisory if you wish, and ask you to keep the details private until a fix is released.

## Supported versions

Only the **latest minor release line** receives security fixes (for example, if 2.22.x is the latest minor line, only 2.22.x releases are supported). Older releases do not receive fixes; upgrade to the latest minor release.

| Version | Supported |
| --- | --- |
| Latest minor release line | Yes |
| Any older release | No |

## Scope

In scope: code in this repository, including the API, MCP server, workers, bundled plugins, console, TUI, the MCP stdio bridge and the deployment files in `deploy/`.

Out of scope: vulnerabilities in third-party dependencies that have no impact on BrainAPI (report them to the dependency's maintainers), findings that need physical access or an already-compromised host, and denial-of-service tests against systems you do not own.

## Safe harbour

This section applies only to security research on BrainAPI that meets **all** of the conditions below.

**Who we are.** "We", "us" and "our" mean Lumen Platforms, Inc., which maintains BrainAPI.

**What we can authorise.** We can authorise research only on things we control: the BrainAPI code in this repository and our own systems, including the hosted BrainAPI service we run (the managed BrainAPI cloud and dashboard at brain-api.dev). We **cannot** authorise research on:

- BrainAPI instances that other people or organisations run themselves (self-hosted), or the data in them. The operator of an instance decides who may test it, not us. If you want to test someone else's instance, get the operator's written permission first.
- services run by third parties, such as hosting, cloud and SaaS providers, dependency maintainers, package registries and GitHub;
- customer data, or other people's accounts and data, anywhere.

Research on those is not covered by this section, even if it involves BrainAPI code.

**Conditions.** Your research is covered if you:

1. act in good faith, to find and help fix security problems, and only in ways you reasonably believe will not harm other people or their systems;
2. test only your own installation of BrainAPI, or an installation whose operator has given you written permission, or our hosted BrainAPI service (the managed BrainAPI cloud and dashboard at brain-api.dev), using only your own account and data;
3. do not access, change, keep or share data that is not yours, except the minimum needed to show the problem, and do not use, keep or publish personal data you find; if you see data that is not yours, stop and tell us;
4. do not degrade, disrupt or deny service to any system, including by denial-of-service, load or brute-force tests against systems you do not own;
5. do not use social engineering, phishing or physical attacks against us, our staff, our users or their operators;
6. do not demand payment, credit or anything else in exchange for not disclosing or for not exploiting a vulnerability, and do not exploit a vulnerability beyond what is needed to show it;
7. report the vulnerability to us privately through the channel in "Reporting a vulnerability" **before** telling anyone else, and give us a reasonable time to fix it (we suggest at least 90 days, or less if we agree) before you publish details;
8. follow the rest of this policy, including the "Scope" section.

**What we say and do.** If you meet these conditions, we consider your research to be **authorised** by us, and we will not bring a civil claim or initiate a complaint against you for that research under computer-misuse or anti-hacking laws, including the US Computer Fraud and Abuse Act, or under anti-circumvention laws, including the US Digital Millennium Copyright Act (17 U.S.C. § 1201) and equivalent laws. If you tell us about a possible claim by someone else in connection with research that met these conditions, we will say that the research was authorised by us, to the extent we are able to say so.

**What we cannot do.** We can only speak for Lumen Platforms, Inc. We cannot give you immunity from criminal law, from law-enforcement or other authorities, or from third parties such as operators of self-hosted instances, hosting providers or other companies. We cannot bind them. Laws that apply to you, including the laws of the country where you are or where a system is, still apply. This section is not legal advice, and if you are unsure whether something is allowed, ask us before you do it.

**Legal process and other limits.** Nothing in this section limits our ability to comply with a legal obligation, court order, or request from law enforcement or a regulator, or to act to protect our users, our systems or other people from harm. If your research breaks the conditions above, it is not covered, and we may take any steps the law allows, including asking you to stop.

**No reward.** This section does not create a bug bounty or any promise of payment, reward or other benefit. We may credit you in a security advisory if you wish.

**Who can take part.** Anyone may report a vulnerability. We do not offer special terms to minors or to people in sanctioned countries or on sanctions lists, and you are responsible for complying with the laws that apply to you, including export-control and sanctions laws.

If you are not sure whether your planned research is in scope or covered, ask us first at the contact in "Reporting a vulnerability".

## Accidental disclosure

If you commit a token or other private value to a fork or branch, revoke or rotate it immediately. Removing a value from the latest commit is not enough: Git history, forks, caches and logs may keep it.
