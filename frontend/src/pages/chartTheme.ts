export const CHART_GRID = { stroke: 'rgba(255,255,255,0.06)', vertical: false } as const;
export const CHART_AXIS = { stroke: 'rgba(255,255,255,0.15)', tick: { fill: '#525d6e', fontSize: 11 }, tickLine: false } as const;
export const CHART_TOOLTIP = {
  contentStyle: { background: '#111520', border: '1px solid rgba(255,255,255,0.1)', borderRadius: 8, fontSize: 12 },
  labelStyle: { color: '#8892a4' },
} as const;
