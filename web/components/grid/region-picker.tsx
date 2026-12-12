"use client";

import { useState } from "react";
import { Button } from "@/components/ui/button";
import { REGIONS, parsePostcode } from "@/lib/regions";

/**
 * National, one of the 14 regions, or a postcode. The choice lives in the URL
 * (?region=13 or ?postcode=SW1A) so a view can be shared.
 */
export function RegionPicker({
  region,
  postcode,
  onChange,
}: {
  region: number | null;
  postcode: string | null;
  onChange: (next: { region: number | null; postcode: string | null }) => void;
}) {
  const [text, setText] = useState(postcode ?? "");
  const [error, setError] = useState<string | null>(null);

  return (
    <div className="flex flex-wrap items-end gap-3">
      <label className="grid gap-1.5">
        <span className="text-sm font-medium text-ink">Region</span>
        <select
          className="h-11 min-w-56 rounded-lg border border-line bg-surface px-3 text-[15px] text-ink"
          value={postcode ? "postcode" : (region ?? "national")}
          onChange={(e) => {
            const v = e.target.value;
            setText("");
            setError(null);
            onChange({ region: v === "national" ? null : Number(v), postcode: null });
          }}
        >
          <option value="national">GB (national)</option>
          {Object.entries(REGIONS).map(([id, name]) => (
            <option key={id} value={id}>
              {name}
            </option>
          ))}
          {postcode && <option value="postcode">Postcode {postcode}</option>}
        </select>
      </label>
      <form
        className="flex items-end gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          const pc = parsePostcode(text);
          if (!pc) {
            setError("Enter the first part of a UK postcode, e.g. SW1A or RG10");
            return;
          }
          setError(null);
          onChange({ region: null, postcode: pc });
        }}
      >
        <label className="grid gap-1.5">
          <span className="text-sm font-medium text-ink">or postcode</span>
          <input
            className="h-11 w-32 rounded-lg border border-line bg-surface px-3 font-mono text-[15px] text-ink uppercase"
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="SW1A"
            aria-invalid={error ? true : undefined}
            aria-describedby={error ? "postcode-error" : undefined}
          />
        </label>
        <Button type="submit" variant="outline" className="h-11 px-4 text-[15px]">
          Go
        </Button>
      </form>
      {error && (
        <p id="postcode-error" className="w-full text-sm text-danger">
          {error}
        </p>
      )}
    </div>
  );
}
