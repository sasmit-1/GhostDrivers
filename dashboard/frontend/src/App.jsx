import { useState } from 'react';
import { useWebSocket } from './hooks/useWebSocket';
import { TrainingStats } from './components/TrainingStats';
import { RewardChart } from './components/RewardChart';
import { ActionDistribution } from './components/ActionDistribution';
import { FrameViewer } from './components/FrameViewer';
import { Terminal, Square, Play, Pause } from 'lucide-react';
import './index.css';

// Mock data structure to show while waiting for real signal
const emptyData = {
  total_steps: 0,
  episode: 0,
  episode_reward: 0,
  mean_reward_100: 0,
  entropy: 0,
  value_loss: 0,
  policy_loss: 0,
  fps: 0,
  current_frame: null,
  action_distribution: [0, 0],
  reward_history: []
};

function App() {
  const { data: wsData, isConnected } = useWebSocket('ws://127.0.0.1:8000/stream');
  
  // Real data or empty mock
  const data = wsData || emptyData;

  const handlePause = async () => {
    try {
      await fetch('http://127.0.0.1:8000/pause', { method: 'POST' });
    } catch (e) {
      console.error(e);
    }
  };

  const handleResume = async () => {
    try {
      await fetch('http://127.0.0.1:8000/resume', { method: 'POST' });
    } catch (e) {
      console.error(e);
    }
  };

  return (
    <div className="layout">
      {/* Header */}
      <header className="header">
        <div className="logo-group">
          <Terminal size={24} color="#00ff88" />
          <h1 className="title">GHOSTDRIVER</h1>
          <div className={`status-indicator ${isConnected ? 'active' : 'inactive'}`} />
          <span className="status-text">{isConnected ? 'ONLINE' : 'OFFLINE'}</span>
        </div>
        <div className="controls">
          <button className="btn btn-primary" onClick={handleResume} aria-label="Resume">
            <Play size={16} /> RESUME
          </button>
          <button className="btn btn-warning" onClick={handlePause} aria-label="Pause">
            <Pause size={16} /> PAUSE
          </button>
          <button className="btn btn-danger" aria-label="Emergency Stop">
            <Square size={16} /> E-STOP F12
          </button>
        </div>
      </header>

      {/* Main Grid Content */}
      <main className="main-grid">
        <div className="left-column">
          <FrameViewer frameBase64={data.current_frame} />
          <ActionDistribution data={data} actionLabels={['Jump', 'Noop']} />
        </div>
        
        <div className="right-column">
          <TrainingStats data={data} />
        </div>

        <div className="bottom-span">
          <RewardChart data={data} />
        </div>
      </main>
    </div>
  );
}

export default App;
