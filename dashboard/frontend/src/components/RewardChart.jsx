import React from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';

export function RewardChart({ data }) {
  if (!data || !data.reward_history || data.reward_history.length === 0) {
    return <div className="card-container"><div className="panel-title">REWARD TRAJECTORY (AWAITING DATA)</div></div>;
  }

  // Format array into proper objects for recharts
  const chartData = data.reward_history.map((r, i) => ({
    episode: data.episode - data.reward_history.length + i + 1,
    reward: r
  }));

  // We add a rudimentary moving average for visualization
  const withMovingAvg = chartData.map((d, i, arr) => {
    let sum = 0;
    const window = Math.min(i + 1, 10);
    for (let j = 0; j < window; j++) {
      sum += arr[i - j].reward;
    }
    return { ...d, mean: sum / window };
  });

  return (
    <div className="card-container">
      <div className="panel-title">REWARD TRAJECTORY</div>
      <div className="chart-wrapper">
        <ResponsiveContainer width="100%" height={300}>
          <LineChart data={withMovingAvg}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1a1a2e" vertical={false} />
            <XAxis dataKey="episode" stroke="#4488ff" tick={{ fill: '#4488ff', fontSize: 12, fontFamily: 'monospace' }} />
            <YAxis stroke="#4488ff" tick={{ fill: '#4488ff', fontSize: 12, fontFamily: 'monospace' }} />
            <Tooltip
              contentStyle={{ backgroundColor: '#0a0a0f', borderColor: '#4488ff', color: '#4488ff', fontFamily: 'monospace' }}
              itemStyle={{ color: '#4488ff' }}
            />
            <Legend wrapperStyle={{ fontFamily: 'monospace', fontSize: 12, color: '#4488ff' }} />
            <Line type="monotone" dataKey="reward" stroke="#334466" strokeWidth={1} dot={false} isAnimationActive={false} />
            <Line type="monotone" dataKey="mean" name="Mean (10) Reward" stroke="#00ff88" strokeWidth={2} dot={false} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
