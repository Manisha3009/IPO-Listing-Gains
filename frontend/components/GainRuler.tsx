import { rupees, signed } from "@/lib/format";

const MIN = -40;
const MAX = 100;
const TICKS = [-40, 0, 10, 25, 50, 75, 100];

const position = (value: number) =>
  ((Math.min(Math.max(value, MIN), MAX) - MIN) / (MAX - MIN)) * 100;

/** The issue price is zero. The band is the likely range, the bar is the forecast. */
export function GainRuler({
  gain,
  low,
  high,
  issuePrice,
  reference,
  referenceLabel,
}: {
  gain: number;
  low: number;
  high: number;
  issuePrice: number;
  reference?: number;
  referenceLabel?: string;
}) {
  const price = (value: number) => rupees(issuePrice * (1 + value / 100));
  const showReference = reference !== undefined && Math.abs(position(reference) - position(gain)) > 1;
  return (
    <div
      className="ruler"
      role="img"
      aria-label={`Forecast ${signed(gain)}, likely range ${signed(low)} to ${signed(high)}`}
    >
      <div className="ruler-track">
        <span className="zone zone-loss" style={{ width: `${position(0)}%` }} />
        <span className="zone zone-low" style={{ width: `${position(10) - position(0)}%` }} />
        <span className="zone zone-moderate" style={{ width: `${position(25) - position(10)}%` }} />
        <span className="zone zone-strong" style={{ flex: 1 }} />
        <span
          className="ruler-band"
          style={{ left: `${position(low)}%`, width: `${position(high) - position(low)}%` }}
        />
        <span className="ruler-issue" style={{ left: `${position(0)}%` }} />
        {showReference && (
          <span className="ruler-reference" style={{ left: `${position(reference)}%` }} />
        )}
        <span
          className={gain < 0 ? "ruler-mark ruler-mark-loss" : "ruler-mark"}
          style={{ left: `${position(gain)}%` }}
        />
      </div>
      <div className="ruler-ticks" aria-hidden="true">
        {TICKS.map((tick) => (
          <span
            key={tick}
            className={tick === 0 ? "tick-issue" : undefined}
            style={{ left: `${position(tick)}%` }}
          >
            {tick === 0 ? "Issue price" : signed(tick, 0)}
          </span>
        ))}
      </div>
      <dl className="ruler-key">
        <div>
          <dt>
            <i className="key-mark" /> Forecast
          </dt>
          <dd>
            {signed(gain)} or {price(gain)}
          </dd>
        </div>
        <div>
          <dt>
            <i className="key-band" /> Likely range
          </dt>
          <dd>
            {price(low)} to {price(high)}
          </dd>
        </div>
        {showReference && (
          <div>
            <dt>
              <i className="key-reference" /> {referenceLabel}
            </dt>
            <dd>{signed(reference)}</dd>
          </div>
        )}
      </dl>
    </div>
  );
}
