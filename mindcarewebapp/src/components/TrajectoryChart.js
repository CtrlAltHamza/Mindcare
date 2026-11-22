const CHART = {
  left: 44,
  right: 616,
  top: 20,
  bottom: 202,
};

function clampRisk(value) {
  const risk = Number(value);
  return Number.isFinite(risk) ? Math.max(1, Math.min(8, risk)) : null;
}

function formatDay(value) {
  return new Date(value).toLocaleDateString(undefined, {
    month: 'short',
    day: 'numeric',
  });
}

export default function TrajectoryChart({ history = [], forecast = {}, label }) {
  const points = history
    .map((item) => ({
      timestamp: new Date(item.recorded_at || item.created_at).getTime(),
      risk: clampRisk(item.risk_score ?? item.risk_level),
    }))
    .filter((point) => Number.isFinite(point.timestamp) && point.risk !== null)
    .sort((left, right) => left.timestamp - right.timestamp);

  if (!points.length) {
    return <p className="portal-muted">No trajectory history is available yet.</p>;
  }

  const latest = points[points.length - 1];
  const historyStart = latest.timestamp - 14 * 86400000;
  const visiblePoints = points.filter((point) => point.timestamp >= historyStart);
  const currentRisk = clampRisk(forecast.current_risk) ?? latest.risk;
  const predictedRisk = clampRisk(forecast.predicted_risk_7d) ?? currentRisk;
  const xForTimestamp = (timestamp) =>
    CHART.left + ((timestamp - historyStart) / (21 * 86400000)) * (CHART.right - CHART.left);
  const yForRisk = (risk) =>
    CHART.bottom - ((risk - 1) / 7) * (CHART.bottom - CHART.top);
  const historyPoints = visiblePoints.map((point) => ({
    ...point,
    x: xForTimestamp(point.timestamp),
    y: yForRisk(point.risk),
  }));
  const forecastPoints = Array.from({ length: 8 }, (_, day) => {
    const risk = currentRisk + ((predictedRisk - currentRisk) * day) / 7;
    const timestamp = latest.timestamp + day * 86400000;
    return {
      x: xForTimestamp(timestamp),
      y: yForRisk(risk),
      risk,
      timestamp,
    };
  });
  const asPolyline = (series) => series.map(({ x, y }) => `${x},${y}`).join(' ');

  return (
    <div className="role-portal__trajectory">
      <svg
        className="role-portal__trajectory-chart"
        viewBox="0 0 640 258"
        role="img"
        aria-label={`${label || 'Behavioral-indicator'} history over 14 days and a 7-day forecast on an eight-level scale`}
      >
        {[1, 4, 8].map((risk) => {
          const y = yForRisk(risk);
          return (
            <g key={risk}>
              <line x1={CHART.left} y1={y} x2={CHART.right} y2={y} />
              <text x="24" y={y + 4}>{risk}</text>
            </g>
          );
        })}
        <line
          className="role-portal__trajectory-divider"
          x1={xForTimestamp(latest.timestamp)}
          y1={CHART.top}
          x2={xForTimestamp(latest.timestamp)}
          y2={CHART.bottom}
        />
        {historyPoints.length > 1 && (
          <polyline
            className="role-portal__trajectory-history"
            points={asPolyline(historyPoints)}
          />
        )}
        {historyPoints.map((point, index) => (
          <circle
            className="role-portal__trajectory-history-point"
            key={`${point.timestamp}-${index}`}
            cx={point.x}
            cy={point.y}
            r="4"
          >
            <title>{`${formatDay(point.timestamp)}: historical indicator level ${point.risk.toFixed(1)} of 8`}</title>
          </circle>
        ))}
        <polyline
          className="role-portal__trajectory-forecast"
          points={asPolyline(forecastPoints)}
        />
        <circle
          className="role-portal__trajectory-forecast-point"
          cx={forecastPoints[forecastPoints.length - 1].x}
          cy={forecastPoints[forecastPoints.length - 1].y}
          r="4"
        >
          <title>{`7-day projected indicator level ${predictedRisk.toFixed(1)} of 8`}</title>
        </circle>
        <text x={CHART.left} y="232">14 days prior</text>
        <text x={xForTimestamp(latest.timestamp)} y="232" textAnchor="middle">Latest</text>
        <text x={CHART.right} y="232" textAnchor="end">+7 days</text>
      </svg>
      <div className="role-portal__trajectory-legend" aria-hidden="true">
        <span><i className="role-portal__legend-swatch role-portal__legend-swatch--history" /> Historical risk level</span>
        <span><i className="role-portal__legend-swatch role-portal__legend-swatch--forecast" /> 7-day forecast</span>
      </div>
    </div>
  );
}
