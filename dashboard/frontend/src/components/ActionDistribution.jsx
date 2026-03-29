import React from 'react';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer } from 'recharts';

export function ActionDistribution({ data, actionLabels = [] }) {
  if (!data || !data.action_distribution || data.action_distribution.length === 0) {
    return <div className="card-container"><div className="panel-title">ACTION DISTRIBUTION (AWAITING DATA)</div></div>;
  }

  // Format data for Recharts
  const chartData = data.action_distribution.map((prob, index) => {
    // If we have labels, use them, else fallback to Action N
    const label = actionLabels[index] || `Action ${index}`;
    return { name: label, probability: prob * 100 };
  });

  return (
    <div className="card-container">
      <div className="panel-title">ACTION DISTRIBUTION</div>
      <div className="chart-wrapper">
        <ResponsiveContainer width="100%" height={250}>
          <BarChart data={chartData} layout="vertical" margin={{ top: 5, right: 30, left: 40, bottom: 5 }}>
            <XAxis type="number" domain={[0, 100]} hide />
            <YAxis dataKey="name" type="category" stroke="#00ff88" tick={{ fill: '#00ff88', fontSize: 12, fontFamily: 'monospace' }} />
            <Tooltip
              contentStyle={{ backgroundColor: '#0a0a0f', borderColor: '#00ff88', color: '#00ff88', fontFamily: 'monospace' }}
              itemStyle={{ color: '#00ff88' }}
              cursor={{ fill: '#1a1a2e' }}
            />
            <Bar dataKey="probability" fill="#00ff88" animationDuration={300} barSize={20} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
