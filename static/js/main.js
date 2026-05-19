/*
  static/js/main.js
  =================
  All UI logic is self-contained inside templates/index.html for
  zero-dependency deployment.

  This file is the correct place to add future JS enhancements:
    - WebSocket real-time progress
    - Video thumbnail preview using Canvas API
    - History / recent results (localStorage)
    - Dark/light theme toggle
*/

// ── Video thumbnail preview ─────────────────────────────────────────────────
// Generates a poster frame from the selected video file
// and displays it in the drop zone before upload.

function generateThumbnail(file, imgEl) {
  const url    = URL.createObjectURL(file);
  const video  = document.createElement('video');
  video.src    = url;
  video.muted  = true;
  video.playsInline = true;

  video.addEventListener('loadeddata', () => {
    video.currentTime = Math.min(1, video.duration * 0.1);
  });

  video.addEventListener('seeked', () => {
    const canvas  = document.createElement('canvas');
    canvas.width  = 320;
    canvas.height = 180;
    canvas.getContext('2d').drawImage(video, 0, 0, 320, 180);
    imgEl.src = canvas.toDataURL('image/jpeg', 0.8);
    URL.revokeObjectURL(url);
  });
}

// Export for use in index.html if needed
window.DeepGuard = { generateThumbnail };
