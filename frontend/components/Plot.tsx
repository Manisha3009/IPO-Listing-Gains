"use client";

import { useEffect, useRef, useState } from "react";
import type { Config, Data, Layout } from "plotly.js";
import { COLORS } from "@/lib/format";

type PlotlyModule = typeof import("plotly.js");

const CONFIG: Partial<Config> = { displayModeBar: false, responsive: true };

const AXIS = {
  gridcolor: COLORS.line,
  linecolor: COLORS.line,
  zerolinecolor: "#B9BCB4",
  zerolinewidth: 1,
  tickfont: { color: COLORS.soft, size: 12 },
  title: { font: { color: COLORS.soft, size: 13 }, standoff: 12 },
  automargin: true,
  fixedrange: true,
} satisfies Partial<Layout["xaxis"]>;

function withDefaults(layout: Partial<Layout>, height: number): Partial<Layout> {
  const axis = (own?: Partial<Layout["xaxis"]>) => ({
    ...AXIS,
    ...own,
    title: { ...AXIS.title, ...(own?.title as object) },
  });
  return {
    height,
    margin: { l: 8, r: 12, t: 12, b: 8 },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: "Hind, sans-serif", color: COLORS.ink, size: 13 },
    hoverlabel: {
      bgcolor: "#FFFFFF",
      bordercolor: "#C9CCC4",
      font: { family: "Hind, sans-serif", color: COLORS.ink, size: 13 },
      align: "left",
    },
    bargap: 0.3,
    showlegend: false,
    legend: { orientation: "h", x: 0, y: 1.12, font: { size: 13 } },
    ...layout,
    xaxis: axis(layout.xaxis),
    yaxis: axis(layout.yaxis),
  };
}

/** Small wrapper: loads Plotly in the browser only and redraws when the inputs change. */
export function Plot({
  data,
  layout = {},
  height = 340,
  label,
}: {
  data: Data[];
  layout?: Partial<Layout>;
  height?: number;
  label: string;
}) {
  const node = useRef<HTMLDivElement>(null);
  const [plotly, setPlotly] = useState<PlotlyModule | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let active = true;
    import("plotly.js-basic-dist-min")
      .then((module) => active && setPlotly(module.default as unknown as PlotlyModule))
      .catch(() => active && setFailed(true));
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (plotly && node.current) {
      void plotly.react(node.current, data, withDefaults(layout, height), CONFIG);
    }
  }, [plotly, data, layout, height]);

  useEffect(() => {
    const element = node.current;
    return () => {
      if (plotly && element) plotly.purge(element);
    };
  }, [plotly]);

  if (failed) return <p className="state">The chart could not be loaded. The table has the values.</p>;
  return <div ref={node} role="img" aria-label={label} style={{ minHeight: height }} />;
}
