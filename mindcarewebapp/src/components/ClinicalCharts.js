import { useCallback, useMemo, useRef, useState } from 'react';
import './ClinicalCharts.css';

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function clampRisk(value) {
  const risk = Number(value);
  return Number.isFinite(risk) ? Math.max(1, Math.min(8, risk)) : null;
}

function clampUnit(value) {
  const number = Number(value);
  return Number.isFinite(number) ? Math.max(0, Math.min(1, number)) : 0;
}

function formatDay(value) {
  return new Date(value).toLocaleDateString(undefined, {
    month: 'short',
    day: 'numeric',
  });
}

function formatTimestamp(value) {
  return new Date(value).toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

/* ───────────────────────────────────────────────
   Longitudinal multi-line chart series
   All series are drawn on a shared 1–8 scale so
   risk, PHQ-9 and passive biomarkers stay comparable.
   ─────────────────────────────────────────────── */
const SERIES = [
  {
    key: 'risk',
    label: 'Risk Level',
    unit: '/8',
    color: '#14b8a6',
    scale: (value) => value,
  },
  {
    key: 'phq9',
    label: 'PHQ-9 (scaled)',
    unit: '/8',
    color: '#fbbf24',
    scale: (value) => value == null ? null : clamp(1 + (value / 27) * 7, 1, 8),
  },
  {
    key: 'biomarker',
    label: 'Passive biomarker composite',
    unit: '/8',
    color: '#8b5cf6',
    scale: (value) => value == null ? null : clamp(1 + value * 7, 1, 8),
  },
];

const LONGITUDINAL_VIEW_BOX = '0 0 760 400';
const PLOT_LEFT = 56;
const PLOT_RIGHT = 724;
const PLOT_TOP = 30;
const PLOT_BOTTOM = 328;

function splitRuns(points) {
  const runs = [];
  let run = [];
  for (const point of points) {
    if (point.v == null) {
      if (run.length) runs.push(run);
      run = [];
    } else {
      run.push(point);
    }
  }
  if (run.length) runs.push(run);
  return runs;
}

function asPolyline(points) {
  return points.map(({ x, y }) => `${x},${y}`).join(' ');
}

function cx(...classes) {
  return classes.filter(Boolean).join(' ');
}

/**
 * Interactive SVG time-series chart: historical Risk Level (1–8),
 * PHQ-9 (scaled) and Passive Biomarker Composite across dates,
 * with a shaded confidence band for the 7-Day Trajectory Forecast
 * and hover tooltips for every series.
 */
export function LongitudinalMultiLineChart({
  history = [],
  forecast = {},
  label = 'Longitudinal indicators',
}) {
  const [tooltip, setTooltip] = useState(null);
  const hostRef = useRef(null);
  const historyPoints = useMemo(() => {
    return history
      .map((item) => {
        const timestamp = new Date(
          item.recorded_at ?? item.created_at ?? item.date
        ).getTime();
        if (!Number.isFinite(timestamp)) return null;
        return {
          timestamp,
          risk: clampRisk(item.risk_score ?? item.risk_level),
          phq9: item.phq9,
          biomarker: item.biomarker ?? item.biomarker_composite,
          isForecast: false,
        };
      })
      .filter(Boolean)
      .sort((left, right) => left.timestamp - right.timestamp);
  }, [history]);

  const latestHistory = historyPoints[historyPoints.length - 1];
  const baseTimestamp = latestHistory ? latestHistory.timestamp : Date.now();

  const forecastPoints = useMemo(() => {
    const explicit =
      Array.isArray(forecast.trajectory) && forecast.trajectory.length > 0
        ? forecast.trajectory
        : null;
    if (explicit) {
      return explicit
        .map((item) => {
          const timestamp = new Date(
            item.date ?? item.recorded_at ?? item.created_at
          ).getTime();
          const risk = clampRisk(item.risk ?? item.risk_level);
          if (!Number.isFinite(timestamp) || risk == null) return null;
          return {
            timestamp,
            risk,
            phq9: item.phq9,
            biomarker: item.biomarker ?? item.biomarker_composite,
            lo: clampRisk(item.lo ?? item.lower),
            hi: clampRisk(item.hi ?? item.upper),
            isForecast: true,
          };
        })
        .filter(Boolean)
        .sort((left, right) => left.timestamp - right.timestamp);
    }
    const current =
      clampRisk(forecast.current_risk) ?? latestHistory?.risk ?? null;
    const predicted = clampRisk(forecast.predicted_risk_7d) ?? current;
    if (current == null || predicted == null) return [];
    return Array.from({ length: 8 }, (_, day) => {
      const timestamp = baseTimestamp + day * 86400000;
      const risk = current + ((predicted - current) * day) / 7;
      const halfWidth = Math.min(1.2, 0.14 * (day + 1));
      return {
        timestamp,
        risk,
        phq9: null,
        biomarker: null,
        lo: Math.max(1, risk - halfWidth),
        hi: Math.min(8, risk + halfWidth),
        isForecast: true,
      };
    });
  }, [historyPoints, forecast, baseTimestamp, latestHistory]);

  const allPoints = useMemo(() => [...historyPoints, ...forecastPoints], [
    historyPoints,
    forecastPoints,
  ]);
  const extent = useMemo(() => {
    if (!allPoints.length) return null;
    const min = Math.min(...allPoints.map((point) => point.timestamp));
    const max = Math.max(...allPoints.map((point) => point.timestamp));
    const pad = (max - min) * 0.05 || 86400000;
    return [min - pad, max + pad];
  }, [allPoints]);

  const xFor = useCallback(
    (timestamp) => {
      if (!extent) return PLOT_LEFT;
      return (
        PLOT_LEFT +
        ((timestamp - extent[0]) / (extent[1] - extent[0])) *
          (PLOT_RIGHT - PLOT_LEFT)
      );
    },
    [extent]
  );

  const yFor = (value) =>
    value == null
      ? null
      : PLOT_BOTTOM - ((value - 1) / 7) * (PLOT_BOTTOM - PLOT_TOP);

  const seriesPoints = useMemo(() => {
    return SERIES.map((series) =>
      allPoints.map((point) => {
        let raw;
        if (series.key === 'risk') raw = point.risk;
        else if (series.key === 'phq9') raw = point.phq9;
        else raw = point.biomarker;
        const v = series.scale(raw);
        return { ...point, x: xFor(point.timestamp), y: yFor(v), v };
      })
    );
  }, [allPoints, xFor]);

  const bandPath = useMemo(() => {
    const bandPoints = forecastPoints.filter(
      (point) => point.risk != null && point.lo != null && point.hi != null
    );
    if (bandPoints.length < 2) return null;
    const top = bandPoints
      .map((point) => `${xFor(point.timestamp)},${yFor(point.hi)}`)
      .join(' ');
    const bottom = bandPoints
      .slice()
      .reverse()
      .map((point) => `${xFor(point.timestamp)},${yFor(point.lo)}`)
      .join(' ');
    return `M${top} L${bottom} Z`;
  }, [forecastPoints, xFor, yFor]);

  const handleMouseMove = useCallback((event) => {
    const host = hostRef.current;
    if (!host) return;
    const rect = host.getBoundingClientRect();
    setTooltip({ x: event.clientX - rect.left, y: event.clientY - rect.top });
  }, []);

  const handleMouseLeave = useCallback(() => setTooltip(null), []);


  const nearestIndex = useMemo(() => {
    if (!tooltip) return -1;
    let best = -1;
    let bestDistance = Infinity;
    for (const [index, point] of allPoints.entries()) {
      const distance = Math.abs(point.x - tooltip.x);
      if (distance < bestDistance) {
        bestDistance = distance;
        best = index;
      }
    }
    return bestDistance <= 60 ? best : -1;
  }, [tooltip, allPoints]);

  const nearest = nearestIndex >= 0 ? allPoints[nearestIndex] : null;
  const tooltipData = nearest
    ? {
        date: formatTimestamp(nearest.timestamp),
        kind: nearest.isForecast ? '7-day forecast' : 'Saved history',
        values: SERIES.flatMap((series, seriesIndex) => {
          const value = seriesPoints[seriesIndex][nearestIndex]?.v;
          return value == null ? [] : [{ series, value }];
        }),
      }
    : null;

  if (allPoints.length === 0) {
    return (
      <div className="clinical-chart__panel" role="region" aria-label={label}>
        <p className="clinical-chart__empty">
          No longitudinal data is available yet.
        </p>
      </div>
    );
  }

  const hostWidth =
    hostRef.current && hostRef.current.getBoundingClientRect
      ? hostRef.current.getBoundingClientRect().width
      : 760;
  return (
    <div className="clinical-chart__panel" role="region" aria-label={label}>
      <div
        className="clinical-chart__tooltip-host"
        ref={hostRef}
        onMouseMove={handleMouseMove}
        onMouseLeave={handleMouseLeave}
        style={{ position: 'relative' }}
      >
        <svg
          className="role-portal__trajectory-chart clinical-chart__root clinical-chart__longitudinal"
          viewBox={LONGITUDINAL_VIEW_BOX}
          role="img"
          aria-label={`${label || 'Longitudinal indicators'} — risk level, PHQ-9 and passive biomarker composite on a shared 1–8 scale`}
        >
          {[1, 4, 8].map((risk) => (
            <g key={risk}>
              <line
                x1={PLOT_LEFT}
                y1={yFor(risk)}
                x2={PLOT_RIGHT}
                y2={yFor(risk)}
                className="clinical-chart__grid-line"
              />
              <text
                x={PLOT_LEFT - 10}
                y={yFor(risk) + 4}
                className="clinical-chart__axis-label"
                textAnchor="end"
                dominantBaseline="middle"
              >
                {risk}
              </text>
            </g>
          ))}
          {latestHistory && (
            <line
              x1={xFor(latestHistory.timestamp)}
              y1={PLOT_TOP}
              x2={xFor(latestHistory.timestamp)}
              y2={PLOT_BOTTOM}
              className="clinical-chart__divider"
            />
          )}
          {bandPath && <path className="clinical-chart__band" d={bandPath} />}
          {seriesPoints.map((points, seriesIndex) => {
            const runs = splitRuns(points);
            return runs.map((run, runIndex) => (
              <polyline
                key={runIndex}
                className={`clinical-chart__series clinical-chart__series--${SERIES[seriesIndex].key}`}
                points={asPolyline(run)}
              />
            ));
          })}
          {seriesPoints.flatMap((points, seriesIndex) =>
            points.map((point, pointIndex) => {
              if (point.v == null) return null;
              const active =
                nearestIndex >= 0 &&
                pointIndex === nearestIndex &&
                seriesPoints[seriesIndex][nearestIndex]?.x === point.x;
              return (
                <circle
                  key={`${seriesIndex}-${pointIndex}`}
                  className={cx(
                    'clinical-chart__point',
                    `clinical-chart__point--${SERIES[seriesIndex].key}`,
                    active ? 'clinical-chart__point--active' : null
                  )}
                  cx={point.x}
                  cy={point.y}
                  r={active ? 5 : 3}
                >
                  <title>
                    {`${formatTimestamp(point.timestamp)} · ${SERIES[seriesIndex].label} ${point.v.toFixed(1)}${SERIES[seriesIndex].unit}`}
                  </title>
                </circle>
              );
            })
          )}
          {allPoints.length > 0 && (
            <g>
              <text
                x={PLOT_LEFT}
                y={PLOT_BOTTOM + 22}
                className="clinical-chart__axis-label"
                textAnchor="start"
              >
                {formatDay(allPoints[0].timestamp)}
              </text>
              {latestHistory && (
                <text
                  x={xFor(latestHistory.timestamp)}
                  y={PLOT_BOTTOM + 22}
                  className="clinical-chart__axis-label"
                  textAnchor="middle"
                >
                  Latest
                </text>
              )}
              {forecastPoints.length > 0 && (
                <text
                  x={PLOT_RIGHT}
                  y={PLOT_BOTTOM + 22}
                  className="clinical-chart__axis-label"
                  textAnchor="end"
                >
                  {formatDay(
                    forecastPoints[forecastPoints.length - 1].timestamp
                  )}
                </text>
              )}
            </g>
          )}
        </svg>

        {tooltipData && (
          <div
            className="clinical-chart__tooltip"
            role="tooltip"
            style={{
              left: Math.max(8, Math.min(tooltip.x + 10, hostWidth - 240)),
              top: tooltip.y + 14,
            }}
          >
            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                marginBottom: 6,
              }}
            >
              <time>{tooltipData.date}</time>
              <span className="clinical-chart__tooltip-kind">
                {tooltipData.kind}
              </span>
            </div>
            {tooltipData.values.map(({ series, value }, index) => (
              <div key={index} className="clinical-chart__tooltip-line">
                <span
                  className="clinical-chart__tooltip-dot"
                  style={{ backgroundColor: series.color }}
                />
                <span>{series.label}</span>
                <span style={{ color: '#f1f5f9', fontWeight: 700 }}>
                  {value.toFixed(1)}{series.unit}
                </span>
              </div>
            ))}
          </div>
        )}
      </div>
      <p className="clinical-chart__caption">
        Risk level runs on the eight-level scale; PHQ-9 and biomarker composite
        are scaled to 1–8 for comparison. The shaded band shows the 7-day
        trajectory confidence interval.
      </p>
    </div>
  );
}

/* ───────────────────────────────────────────────
   Radar / spider chart
   ─────────────────────────────────────────────── */
const RADAR_VIEW_BOX = '0 0 380 440';
const RADAR_CX = 190;
const RADAR_CY = 175;
const RADAR_OUTER_R = 120;

const DEFAULT_RADAR_AXES = [
  { key: 'affective_flatness', label: 'Affective Flatness' },
  { key: 'psychomotor_slumping', label: 'Psychomotor Slumping' },
  { key: 'vocal_monotony', label: 'Vocal Monotony' },
  { key: 'cognitive_distortion', label: 'Cognitive Distortion' },
  { key: 'autonomic_stress', label: 'Autonomic Stress (rPPG)' },
  { key: 'perceived_stress', label: 'Perceived Stress (PSS)' },
];

function radarAngle(index, total) {
  return -Math.PI / 2 + (index * 2 * Math.PI) / total;
}

function radarPoint(value, angle, radius) {
  return {
    x: RADAR_CX + radius * value * Math.cos(angle),
    y: RADAR_CY - radius * value * Math.sin(angle),
  };
}

function polygonPoints(values, radius) {
  return values
    .map((value, index) => {
      const point = radarPoint(value, radarAngle(index, values.length), radius);
      return `${point.x},${point.y}`;
    })
    .join(' ');
}

/**
 * Six-axis SVG radar/spider chart comparing the student's Personal Baseline
 * (dashed slate polygon) against their Current Session (filled teal/amber
 * polygon) across affective, psychomotor, vocal, cognitive, autonomic and
 * perceived stress indicators.
 */
export function BiomarkerRadarChart({
  baseline = [],
  current = [],
  axes = DEFAULT_RADAR_AXES,
  label = 'Biomarker radar chart',
}) {
  const baselineValues = useMemo(
    () => axes.map((_, index) => clampUnit(baseline[index])),
    [baseline, axes.length]
  );
  const currentValues = useMemo(
    () => axes.map((_, index) => clampUnit(current[index])),
    [current, axes.length]
  );
  const elevated = currentValues.some((value) => value >= 0.6);
  const currentColor = elevated ? '#fbbf24' : '#14b8a6';
  const baselinePoints = polygonPoints(baselineValues, RADAR_OUTER_R);
  const currentPoints = polygonPoints(currentValues, RADAR_OUTER_R);
  const ringLevels = [0.25, 0.5, 0.75, 1.0];

  return (
    <div className="clinical-chart__panel" role="region" aria-label={label}>
      <svg
        className="clinical-chart__root clinical-chart__radar"
        viewBox={RADAR_VIEW_BOX}
        role="img"
        aria-label={`${label || 'Biomarker radar'} — personal baseline versus current session across six stress indicators`}
      >
        {ringLevels.map((level) => (
          <polygon
            key={level}
            className="clinical-chart__ring"
            points={polygonPoints(
              Array(axes.length).fill(level),
              RADAR_OUTER_R * level
            )}
          />
        ))}
        {axes.map((_, index) => {
          const outer = radarPoint(
            1,
            radarAngle(index, axes.length),
            RADAR_OUTER_R
          );
          return (
            <line
              key={index}
              className="clinical-chart__axis"
              x1={RADAR_CX}
              y1={RADAR_CY}
              x2={outer.x}
              y2={outer.y}
            />
          );
        })}
        <polygon
          className="clinical-chart__baseline"
          points={baselinePoints}
        />
        <polygon
          className={cx(
            'clinical-chart__current',
            elevated
              ? 'clinical-chart__current--elevated'
              : 'clinical-chart__current--baseline'
          )}
          points={currentPoints}
          fillOpacity={0.22}
        />

        {baselineValues.map((value, index) => {
          const point = radarPoint(
            value,
            radarAngle(index, axes.length),
            RADAR_OUTER_R
          );
          return (
            <circle
              key={`baseline-${index}`}
              className="clinical-chart__vertex clinical-chart__vertex--baseline"
              cx={point.x}
              cy={point.y}
              r={3}
            >
              <title>
                {`${axes[index]?.label}: personal baseline ${value.toFixed(2)}`}
              </title>
            </circle>
          );
        })}
        {currentValues.map((value, index) => {
          const point = radarPoint(
            value,
            radarAngle(index, axes.length),
            RADAR_OUTER_R
          );
          return (
            <circle
              key={`current-${index}`}
              className={cx(
                'clinical-chart__vertex',
                'clinical-chart__vertex--current',
                elevated ? 'clinical-chart__vertex--current--elevated' : null
              )}
              cx={point.x}
              cy={point.y}
              r={4}
            >
              <title>
                {`${axes[index]?.label}: current session ${value.toFixed(2)}`}
              </title>
            </circle>
          );
        })}
        {axes.map((axis, index) => {
          const outer = radarPoint(
            1,
            radarAngle(index, axes.length),
            RADAR_OUTER_R * 1.16
          );
          const value = currentValues[index];
          const cos = Math.cos(radarAngle(index, axes.length));
          return (
            <text
              key={index}
              className="clinical-chart__axis-label"
              x={outer.x}
              y={outer.y}
              textAnchor={cos > 0.15 ? 'start' : cos < -0.15 ? 'end' : 'middle'}
              dominantBaseline="middle"
              style={{
                transform:
                  cos > 0.15
                    ? 'translateX(8px)'
                    : cos < -0.15
                      ? 'translateX(-8px)'
                      : 'none',
              }}
            >
              {axis.label}
              <tspan
                x={outer.x}
                dy="1.5em"
                fill={value == null ? '#94a3b8' : currentColor}
                style={{ fontWeight: 600, fontSize: 11 }}
              >
                {value == null ? 'no data' : value.toFixed(2)}
              </tspan>
            </text>
          );
        })}
      </svg>
      <div className="clinical-chart__legend">
        <div className="clinical-chart__legend-item">
          <span className="clinical-chart__legend-swatch clinical-chart__legend-swatch--baseline" />
          <span>Personal baseline (prior reports)</span>
        </div>
        <div className="clinical-chart__legend-item">
          <span
            className={cx(
              'clinical-chart__legend-swatch',
              `clinical-chart__legend-swatch--${
                elevated ? 'elevated' : 'current'
              }`
            )}
          />
          <span>Current session</span>
        </div>
      </div>
      <p className="clinical-chart__caption">
        Values are normalized 0.0 (centre) to 1.0 (outer ring) from recorded
        check-in indicators. Axes without recorded data sit at the centre and
        are marked "no data". Descriptive observations only — not a diagnosis.
      </p>
    </div>
  );
}

/* ───────────────────────────────────────────────
   Cohort distribution bar chart
   ─────────────────────────────────────────────── */
const DEFAULT_TIERS = [
  { key: 'LOW_ROUTINE', label: 'Low – routine', color: '#2dd4bf' },
  { key: 'MODERATE_MONITOR', label: 'Moderate – monitor', color: '#fbbf24' },
  { key: 'HIGH_CLINICAL_REFERRAL', label: 'High – clinical referral', color: '#fb923c' },
  { key: 'CRISIS_IMMEDIATE', label: 'Crisis – immediate', color: '#fb7185' },
];

function tierForLevel(level) {
  if (level <= 2) return 'LOW_ROUTINE';
  if (level <= 4) return 'MODERATE_MONITOR';
  if (level <= 6) return 'HIGH_CLINICAL_REFERRAL';
  return 'CRISIS_IMMEDIATE';
}

/**
 * Horizontal stacked SVG bar chart of institutional risk distribution across
 * Levels 1–8, stacked by Stepped Care tier. Descriptive cohort indicators —
 * not individual assessments or diagnoses.
 */
export function CohortDistributionBarChart({
  rows = [],
  tiers = DEFAULT_TIERS,
  label = 'Cohort risk distribution',
}) {
  const normalized = useMemo(() => {
    return rows.map((row) => {
      const rowTiers =
        row.tiers && Object.keys(row.tiers).length > 0
          ? row.tiers
          : { [tierForLevel(row.level)]: row.count };
      return { ...row, tiers: rowTiers };
    });
  }, [rows]);
  const maxCount = Math.max(1, ...normalized.map((row) => row.count));
  const total = normalized.reduce((sum, row) => sum + row.count, 0);
  const plotLeft = 108;
  const plotRight = 700;
  const plotWidth = plotRight - plotLeft;
  const levelCount = normalized.length;

  if (levelCount === 0) {
    return (
      <div className="clinical-chart__panel" role="region" aria-label={label}>
        <p className="clinical-chart__empty">
          No cohort data is available yet.
        </p>
      </div>
    );
  }

  return (
    <div className="clinical-chart__panel" role="region" aria-label={label}>
      <svg
        className="clinical-chart__root clinical-chart__cohort"
        viewBox="0 0 760 420"
        role="img"
        aria-label={`${label} — students per risk level, stacked by stepped-care tier`}
      >
        {[...normalized].reverse().map((row, index) => {
          const level = 8 - index;
          const y = 52 + index * 46;
          const barTop = y + 6;
          const barHeight = 22;
          let x = plotLeft;
          const segments = tiers.map((tier) => {
            const count = Number(row.tiers[tier.key] || 0);
            const width = (count / maxCount) * plotWidth;
            const segment = { tier, count, x, width };
            x += width;
            return segment;
          });
          return (
            <g key={level}>
              <text
                x={plotLeft - 12}
                y={y + barHeight / 2 + 5}
                className="clinical-chart__cohort-label"
                textAnchor="end"
                dominantBaseline="middle"
              >
                Risk level {level}
              </text>
              {segments.map((segment) => {
                if (segment.count <= 0 || segment.width < 1) return null;
                return (
                  <rect
                    key={segment.tier.key}
                    className={cx(
                      'clinical-chart__cohort-segment',
                      `clinical-chart__cohort-segment--${segment.tier.key.toLowerCase()}`
                    )}
                    x={segment.x}
                    y={barTop}
                    width={segment.width}
                    height={barHeight}
                    rx={2}
                  >
                    <title>
                      {`Risk level ${level} · ${segment.tier.label}: ${
                        segment.count
                      } student${segment.count === 1 ? '' : 's'}`}
                    </title>
                  </rect>
                );
              })}
              <text
                x={Math.min(plotRight - 4, x + 8)}
                y={y + barHeight / 2 + 5}
                className="clinical-chart__cohort-count"
                textAnchor="end"
                dominantBaseline="middle"
              >
                {row.count}
              </text>
            </g>
          );
        })}
      </svg>
      <div className="clinical-chart__cohort-legend">
        {tiers.map((tier) => (
          <div key={tier.key} className="clinical-chart__cohort-legend-item">
            <span
              className={cx(
                'clinical-chart__cohort-swatch',
                `clinical-chart__cohort-swatch--${tier.key.toLowerCase()}`
              )}
            />
            <span>{tier.label}</span>
          </div>
        ))}
      </div>
      <p className="clinical-chart__caption">
        {total} student{total === 1 ? '' : 's'} with saved reports across risk
        levels 1–8. Each bar is one level; segments show the stepped-care tier
        share for that level (tier derived from risk level).
      </p>
    </div>
  );
}

