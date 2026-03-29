import React from 'react';

export function FrameViewer({ frameBase64 }) {
  return (
    <div className="card-container flex-col-center">
      <div className="panel-title mb-2">AGENT VISION (84x84)</div>
      <div className="frame-wrapper">
        <div className="scan-line"></div>
        {frameBase64 ? (
          <img 
            src={`data:image/jpeg;base64,${frameBase64}`} 
            alt="Agent Vision" 
            className="pixelated-img"
          />
        ) : (
          <div className="frame-placeholder">
             [NO SIGNAL]
          </div>
        )}
      </div>
    </div>
  );
}
