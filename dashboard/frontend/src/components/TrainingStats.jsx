import React from 'react';

export function TrainingStats({ data }) {
  if (!data) return <div className="stats-container loading">AWAITING TELEMETRY...</div>;

  const stats = [
    { label: "TOTAL STEPS", value: data.total_steps.toLocaleString() },
    { label: "EPISODES", value: data.episode },
    { label: "CURRENT REWARD", value: data.episode_reward.toFixed(1) },
    { label: "MEAN REWARD (100)", value: data.mean_reward_100.toFixed(2), color: 'green' },
    { label: "FPS", value: data.fps.toFixed(1) },
    { label: "ENTROPY", value: data.entropy.toFixed(3), tooltip: "Higher = more exploration" },
    { label: "VALUE LOSS", value: data.value_loss.toFixed(4) },
    { label: "POLICY LOSS", value: data.policy_loss.toFixed(4) },
  ];

  return (
    <div className="stats-grid">
      {stats.map((s, idx) => (
        <div key={idx} className="stat-card" title={s.tooltip}>
          <div className="stat-label">{s.label}</div>
          <div className={`stat-value ${s.color === 'green' ? 'text-accent-green' : ''}`}>
            {s.value}
          </div>
        </div>
      ))}
    </div>
  );
}
