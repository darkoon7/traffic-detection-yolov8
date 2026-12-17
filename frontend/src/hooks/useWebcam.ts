import { useCallback, useEffect, useRef, useState } from 'react';

type CameraStatus = 'idle' | 'requesting' | 'active' | 'denied' | 'error';

export const useWebcam = () => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [status, setStatus] = useState<CameraStatus>('idle');
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const stop = useCallback(() => {
    streamRef.current?.getTracks().forEach(t => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setStatus('idle');
  }, []);

  const start = useCallback(async () => {
    setStatus('requesting');
    setErrorMessage(null);
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error('Camera access needs https or localhost.');
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'environment' },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setStatus('active');
    } catch (err: unknown) {
      const name = err instanceof DOMException ? err.name : '';
      const msg =
        name === 'NotAllowedError' ? 'Camera access denied. Please allow camera permissions.'
        : name === 'NotFoundError' ? 'No camera found on this device.'
        : name === 'NotReadableError' ? 'The camera is being used by another app.'
        : err instanceof Error ? err.message : 'Failed to access camera.';
      setErrorMessage(msg);
      setStatus(name === 'NotAllowedError' ? 'denied' : 'error');
    }
  }, []);

  /** Grab the current video frame as base64 JPEG (without the data: prefix). */
  const captureBase64 = useCallback((quality = 0.7, maxWidth = 960): string | null => {
    const video = videoRef.current;
    if (!video || video.readyState < 2 || !video.videoWidth) return null;
    const canvas = (canvasRef.current ??= document.createElement('canvas'));
    const scale = Math.min(1, maxWidth / video.videoWidth);
    canvas.width = Math.round(video.videoWidth * scale);
    canvas.height = Math.round(video.videoHeight * scale);
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL('image/jpeg', quality).split(',')[1];
  }, []);

  useEffect(() => stop, [stop]);

  return { videoRef, status, errorMessage, start, stop, captureBase64 };
};
