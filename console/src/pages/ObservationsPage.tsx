import { useEffect, useState } from "react";
import {
  Alert,
  Button,
  EmptyState,
  Input,
  ResourceList,
  ResourceListContent,
  ResourceListDescription,
  ResourceListItem,
  ResourceListMetadata,
  ResourceListMetadataItem,
  ResourceListTitle,
  SearchInput,
  Select,
} from "lumen-ui-kit";
import { apiFetch } from "../lib/api";
import {
  FilterBar,
  InlineField,
  JsonInspector,
  Workbench,
} from "../components/Workbench";

interface Observation {
  id: string;
  text: string;
  resource_id?: string;
  metadata?: Record<string, unknown>;
  inserted_at?: string;
}

export default function ObservationsPage() {
  const [observations, setObservations] = useState<Observation[]>([]);
  const [labels, setLabels] = useState<string[]>([]);
  const [query, setQuery] = useState("");
  const [resourceId, setResourceId] = useState("");
  const [selectedLabel, setSelectedLabel] = useState("");
  const [skip, setSkip] = useState(0);
  const [limit] = useState(20);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<Observation | null>(null);
  const [reloadCount, setReloadCount] = useState(0);

  useEffect(() => {
    apiFetch<{ labels?: string[] }>("/retrieve/observations/labels")
      .then((res) => setLabels(res.labels ?? []))
      .catch(() => setLabels([]));
  }, []);

  useEffect(() => {
    let cancelled = false;
    async function load() {
      setLoading(true);
      setError(null);
      try {
        const params = new URLSearchParams({
          limit: String(limit),
          skip: String(skip),
        });
        if (query) params.set("query_text", query);
        if (resourceId) params.set("resource_id", resourceId);
        if (selectedLabel) params.set("labels", selectedLabel);
        const res = await apiFetch<{ observations: Observation[] }>(
          `/retrieve/observations?${params}`,
        );
        if (!cancelled) setObservations(res.observations ?? []);
      } catch (err) {
        if (!cancelled) {
          setObservations([]);
          setSelected(null);
          setError(
            err instanceof Error ? err.message : "Failed to load observations",
          );
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    load();
    return () => {
      cancelled = true;
    };
  }, [query, resourceId, selectedLabel, skip, limit, reloadCount]);

  return (
    <Workbench
      flush
      title="Observations"
      description="Filter and inspect observation records attached to memory resources"
      toolbar={
        <div className="flex flex-col gap-3">
          <FilterBar>
            <SearchInput
              aria-label="Search observations"
              placeholder="Search text…"
              value={query}
              onChange={(e) => {
                setQuery(e.target.value);
                setSkip(0);
              }}
              className="h-9 min-w-[14rem] flex-1"
            />
            <InlineField id="observation-resource-id" label="Resource">
              <Input
                id="observation-resource-id"
                value={resourceId}
                onChange={(e) => {
                  setResourceId(e.target.value);
                  setSkip(0);
                }}
                placeholder="Resource ID"
                className="min-w-[12rem]"
              />
            </InlineField>
            <InlineField id="observation-label" label="Label">
              <Select
                id="observation-label"
                value={selectedLabel}
                onChange={(e) => {
                  setSelectedLabel(e.target.value);
                  setSkip(0);
                }}
              >
                <option value="">All labels</option>
                {labels.map((l) => (
                  <option key={l} value={l}>
                    {l}
                  </option>
                ))}
              </Select>
            </InlineField>
          </FilterBar>
          {error && (
            <Alert variant="danger" title="Failed to load">
              <p>{error}</p>
              <Button
                type="button"
                variant="secondary"
                size="small"
                onClick={() => setReloadCount((c) => c + 1)}
                className="mt-2"
              >
                Retry
              </Button>
            </Alert>
          )}
        </div>
      }
      inspector={
        selected ? (
          <JsonInspector
            title="Observation"
            subtitle={selected.id}
            value={selected}
            onClose={() => setSelected(null)}
          />
        ) : undefined
      }
    >
      <div className="flex min-h-full flex-col">
        {loading ? (
          <p role="status" aria-busy="true" className="p-6 text-lumen-muted-foreground">Loading…</p>
        ) : observations.length === 0 ? (
          error ? null : (
            <div className="p-6">
              {skip > 0 ? (
                <EmptyState
                  title="No observations on this page"
                  description="There are no more observations to show."
                >
                  <Button
                    type="button"
                    variant="secondary"
                    size="small"
                    onClick={() => setSkip(0)}
                  >
                    Back to first page
                  </Button>
                </EmptyState>
              ) : query || resourceId || selectedLabel ? (
                <EmptyState
                  title="No observations match these filters"
                  description="Try a different search, resource or label."
                >
                  <Button
                    type="button"
                    variant="secondary"
                    size="small"
                    onClick={() => {
                      setQuery("");
                      setResourceId("");
                      setSelectedLabel("");
                      setSkip(0);
                    }}
                  >
                    Clear filters
                  </Button>
                </EmptyState>
              ) : (
                <EmptyState
                  title="No observations yet"
                  description="Observations attached to memory resources will appear here."
                />
              )}
            </div>
          )
        ) : (
          <ResourceList className="divide-y divide-lumen-border">
            {observations.map((obs) => {
              const isSelected = selected?.id === obs.id;
              return (
                <ResourceListItem
                  key={obs.id}
                  className={
                    isSelected
                      ? "cursor-pointer bg-lumen-muted px-4 py-3"
                      : "cursor-pointer px-4 py-3 hover:bg-lumen-muted/40"
                  }
                  onClick={() => setSelected(obs)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      setSelected(obs);
                    }
                  }}
                  tabIndex={0}
                  aria-selected={isSelected}
                >
                  <ResourceListContent>
                    <ResourceListTitle>{obs.text}</ResourceListTitle>
                    <ResourceListDescription className="font-mono text-xs">
                      {obs.id}
                    </ResourceListDescription>
                    <ResourceListMetadata>
                      {obs.resource_id ? (
                        <ResourceListMetadataItem>
                          resource {obs.resource_id}
                        </ResourceListMetadataItem>
                      ) : null}
                      {obs.inserted_at ? (
                        <ResourceListMetadataItem>
                          {obs.inserted_at}
                        </ResourceListMetadataItem>
                      ) : null}
                    </ResourceListMetadata>
                  </ResourceListContent>
                </ResourceListItem>
              );
            })}
          </ResourceList>
        )}
        <div className="mt-auto flex gap-2 border-t border-lumen-border p-3">
          <Button
            type="button"
            size="small"
            variant="secondary"
            disabled={skip === 0}
            onClick={() => setSkip(Math.max(0, skip - limit))}
          >
            Prev
          </Button>
          <Button
            type="button"
            size="small"
            variant="secondary"
            disabled={observations.length < limit}
            onClick={() => setSkip(skip + limit)}
          >
            Next
          </Button>
        </div>
      </div>
    </Workbench>
  );
}
