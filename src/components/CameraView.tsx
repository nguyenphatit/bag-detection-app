"use client";

import React, { useRef, useEffect, useState } from 'react';
import { Loader2, ScanLine, X, Eye, Check, Camera } from 'lucide-react';
import { onnxService, type DetectionResult } from '@/services/onnxService';
import { cn } from '@/lib/utils';

/** Minimum time (ms) the bag must stay verified with a stable box before capture */
const STABLE_MS_BEFORE_CAPTURE = 2800;
/** Max corner movement (px in 640×640 model space) between frames to count as stable */
const BOX_STABLE_MAX_DELTA_PX = 20;

function isDetectionBoxStable(prev: number[] | null, curr: number[]): boolean {
    if (!prev || prev.length < 4 || curr.length < 4) return false;
    for (let i = 0; i < 4; i++) {
        if (Math.abs((prev[i] ?? 0) - (curr[i] ?? 0)) > BOX_STABLE_MAX_DELTA_PX) {
            return false;
        }
    }
    return true;
}

export const CameraView: React.FC = () => {
    const videoRef = useRef<HTMLVideoElement>(null);
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const overlayCanvasRef = useRef<HTMLCanvasElement>(null);
    const previewRef = useRef<HTMLDivElement>(null);
    const verifiedSinceRef = useRef<number | null>(null);
    const lastStableBoxRef = useRef<number[] | null>(null);
    const capturedRef = useRef(false);
    const [isScanning, setIsScanning] = useState(false);
    const [isLoading, setIsLoading] = useState(true);
    const [result, setResult] = useState<DetectionResult | null>(null);
    const [error, setError] = useState<string | null>(null);
    const [capturedImageUrl, setCapturedImageUrl] = useState<string | null>(null);

    useEffect(() => {
        const init = async () => {
            try {
                await onnxService.loadModel();
                setIsLoading(false);
            } catch (err) {
                setError('Failed to load the detection model. Please ensure best.onnx is available in the public folder.');
                setIsLoading(false);
            }
        };
        init();
    }, []);

    const startCamera = async () => {
        try {
            verifiedSinceRef.current = null;
            lastStableBoxRef.current = null;
            capturedRef.current = false;
            const stream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: 'environment' },
                audio: false,
            });
            if (videoRef.current) {
                videoRef.current.srcObject = stream;
                setIsScanning(true);
                setError(null);
            }
        } catch (err) {
            setError('Camera access denied or not available.');
        }
    };

    const stopCamera = () => {
        if (videoRef.current && videoRef.current.srcObject) {
            const stream = videoRef.current.srcObject as MediaStream;
            stream.getTracks().forEach(track => track.stop());
            videoRef.current.srcObject = null;
            setIsScanning(false);
        }
    };

    useEffect(() => {
        let animationFrameId: number;

        const processFrame = async () => {
            if (isScanning && videoRef.current && canvasRef.current) {
                const video = videoRef.current;
                const canvas = canvasRef.current;
                const overlay = overlayCanvasRef.current;
                const preview = previewRef.current;
                const ctx = canvas.getContext('2d');

                const clearOverlay = () => {
                    if (!overlay) return;
                    const octx = overlay.getContext('2d');
                    if (!octx) return;
                    const cw = overlay.clientWidth;
                    const ch = overlay.clientHeight;
                    octx.setTransform(1, 0, 0, 1, 0, 0);
                    octx.clearRect(0, 0, cw, ch);
                };

                if (ctx && video.readyState === video.HAVE_ENOUGH_DATA) {
                    canvas.width = video.videoWidth;
                    canvas.height = video.videoHeight;
                    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

                    try {
                        const detection = await onnxService.runInference(canvas);
                        setResult(detection);

                        if (detection.verified) {
                            if (verifiedSinceRef.current === null) {
                                verifiedSinceRef.current = Date.now();
                                lastStableBoxRef.current = detection.box.slice();
                            } else if (!isDetectionBoxStable(lastStableBoxRef.current, detection.box)) {
                                verifiedSinceRef.current = Date.now();
                                lastStableBoxRef.current = detection.box.slice();
                            } else if (
                                !capturedRef.current &&
                                Date.now() - verifiedSinceRef.current >= STABLE_MS_BEFORE_CAPTURE
                            ) {
                                capturedRef.current = true;
                                const dataUrl = canvas.toDataURL('image/jpeg', 0.92);
                                setCapturedImageUrl(dataUrl);
                                setResult(null);
                                stopCamera();
                            } else {
                                lastStableBoxRef.current = detection.box.slice();
                            }
                        } else {
                            verifiedSinceRef.current = null;
                            lastStableBoxRef.current = null;
                        }

                        if (overlay && preview && detection.box.length >= 4) {
                            const x1 = detection.box[0] ?? 0;
                            const y1 = detection.box[1] ?? 0;
                            const x2 = detection.box[2] ?? 0;
                            const y2 = detection.box[3] ?? 0;
                            const vw = video.videoWidth;
                            const vh = video.videoHeight;
                            const cw = preview.clientWidth;
                            const ch = preview.clientHeight;
                            const dpr = typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1;

                            overlay.width = Math.round(cw * dpr);
                            overlay.height = Math.round(ch * dpr);
                            const octx = overlay.getContext('2d');
                            if (octx && vw > 0 && vh > 0) {
                                octx.setTransform(dpr, 0, 0, dpr, 0, 0);
                                octx.clearRect(0, 0, cw, ch);

                                // Box is in 640×640 space (same stretch as onnxService resize of full frame).
                                const vx1 = (x1 / 640) * vw;
                                const vy1 = (y1 / 640) * vh;
                                const vx2 = (x2 / 640) * vw;
                                const vy2 = (y2 / 640) * vh;

                                const scale = Math.max(cw / vw, ch / vh);
                                const dispW = vw * scale;
                                const dispH = vh * scale;
                                const left = (cw - dispW) / 2;
                                const top = (ch - dispH) / 2;

                                const cx1 = left + vx1 * scale;
                                const cy1 = top + vy1 * scale;
                                const cx2 = left + vx2 * scale;
                                const cy2 = top + vy2 * scale;

                                const w = cx2 - cx1;
                                const h = cy2 - cy1;

                                octx.strokeStyle = detection.verified
                                    ? 'rgba(16, 185, 129, 0.95)'
                                    : 'rgba(234, 179, 8, 0.95)';
                                octx.lineWidth = 3;
                                octx.strokeRect(cx1, cy1, w, h);
                                octx.fillStyle = detection.verified
                                    ? 'rgba(16, 185, 129, 0.95)'
                                    : 'rgba(234, 179, 8, 0.95)';
                                octx.font = 'bold 14px system-ui, sans-serif';
                                const label = `${detection.confidence}`;
                                octx.fillText(label, cx1 + 4, Math.max(cy1 - 6, 16));
                            }
                        } else {
                            clearOverlay();
                        }
                    } catch (err) {
                        console.error('Inference error:', err);
                        clearOverlay();
                    }
                } else {
                    clearOverlay();
                }
            }
            animationFrameId = requestAnimationFrame(processFrame);
        };

        if (isScanning) {
            processFrame();
        }

        return () => cancelAnimationFrame(animationFrameId);
    }, [isScanning]);

    useEffect(() => {
        if (isScanning) return;
        const overlay = overlayCanvasRef.current;
        if (!overlay) return;
        const octx = overlay.getContext('2d');
        if (!octx) return;
        octx.setTransform(1, 0, 0, 1, 0, 0);
        octx.clearRect(0, 0, overlay.width, overlay.height);
    }, [isScanning]);

    if (isLoading) {
        return (
            <div className="flex flex-col items-center w-full max-w-md mx-auto">
                <div className="relative w-full bg-zinc-900 rounded-2xl overflow-hidden border border-zinc-800 shadow-2xl" >
                    <div className="absolute inset-0 flex flex-col items-center justify-center gap-6 z-10 animate-feedback-enter px-8">
                        <div className="w-20 h-20 rounded-full bg-primary/10 flex items-center justify-center shadow-inner ring-1 ring-primary/20">
                            <Loader2 className="w-10 h-10 animate-spin text-primary" />
                        </div>
                        <div className="text-center space-y-2">
                            <p className="text-white font-semibold text-base">Initializing AI Model...</p>
                            <p className="text-white/60 text-sm leading-relaxed max-w-[240px]">
                                This may take a few seconds...
                            </p>
                        </div>
                    </div>
                </div >
            </div >
        )
    }

    function captureSuccessView() {
        return (
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-6 z-10 animate-feedback-enter px-8 pointer-events-none">
                <div className="pointer-events-auto flex flex-col items-center gap-6 w-full max-w-[280px]">
                    <div className="w-16 h-16 rounded-full bg-green-success flex items-center justify-center ring-1 ring-green-success/30">
                        <Check className="w-9 h-9 text-white" />
                    </div>
                    <div className="text-center space-y-1 bg-green-success px-4 py-2 rounded-full">
                        <p className="text-white text-base">Looking great - bag approved</p>
                    </div>
                    <button
                        onClick={() => {
                            setResult(null);
                            setError(null);
                            setCapturedImageUrl(null);
                            startCamera();
                        }}
                        className="flex items-center gap-2 text-white text-base bg-primary px-4 py-2 rounded-full">
                        <Camera className="w-4 h-4" />
                        <p className="text-white text-base">Scan again</p>
                    </button>
                </div>
            </div>
        );
    }

    function idleView() {
        return (
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-6 z-10 animate-feedback-enter px-8">
                <div className="w-20 h-20 rounded-full bg-primary/10 flex items-center justify-center shadow-inner ring-1 ring-primary/20">
                    <ScanLine className="w-10 h-10 text-primary" />
                </div>
                <div className="text-center space-y-2">
                    <p className="text-white font-semibold text-base">Ready to scan your bag</p>
                    <p className="text-white/60 text-sm leading-relaxed max-w-[240px]">
                        We'll check it meets the requirements in seconds
                    </p>
                </div>
                <button
                    onClick={startCamera}
                    className="px-8 py-3.5 rounded-full bg-primary text-primary-foreground font-semibold text-base transition-all duration-200 active:scale-95 shadow-lg shadow-primary/25 hover:shadow-xl hover:shadow-primary/30 cursor-pointer"
                >
                    Open Camera
                </button>
            </div>
        )
    }

    function errorView(error: string) {
        return (
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-4 z-10 px-8 animate-feedback-enter">
                <div className="w-16 h-16 rounded-full bg-destructive/15 flex items-center justify-center ring-1 ring-destructive/20">
                    <X className="w-8 h-8 text-destructive" />
                </div>
                <div className="text-center space-y-1">
                    <p className="text-white font-semibold text-sm">Camera unavailable</p>
                    <p className="text-white/60 text-xs">{error}</p>
                </div>
                <button
                    onClick={startCamera}
                    className="px-6 py-2.5 rounded-full bg-primary text-primary-foreground font-medium text-sm transition-all duration-200 active:scale-95 cursor-pointer"
                >
                    Try Again
                </button>
            </div>
        )
    }

    function scanningView() {
        return (
            <>
                <div className="absolute top-5 left-3 right-14 z-20 animate-feedback-enter">
                    <div
                        className={cn(
                            "inline-flex items-center gap-2 px-4 py-2 rounded-2xl backdrop-blur-md shadow-lg transition-colors duration-300",
                            result?.verified ? "bg-green-success/80" : "bg-zinc-900/70"
                        )}
                    >
                        {result?.verified && (
                            <Eye className="w-3.5 h-3.5 text-primary-foreground flex-shrink-0" />
                        )}
                        <span
                            className={cn(
                                "text-xs font-semibold tracking-wide leading-snug",
                                result?.verified ? "text-primary-foreground" : "text-zinc-400"
                            )}
                        >
                            {result?.verified
                                ? `Bag detected — hold steady ~${Math.round(STABLE_MS_BEFORE_CAPTURE / 1000)}s to capture`
                                : "Position your bag inside the outline to capture"}
                        </span>
                    </div>
                </div>

                {/* Close button */}
                <button
                    onClick={stopCamera}
                    className="absolute top-4 right-4 z-20 w-10 h-10 rounded-full bg-zinc-900/60 backdrop-blur-md flex items-center justify-center transition-all duration-200 active:scale-90 hover:bg-zinc-900/80"
                >
                    <X className="w-5 h-5 text-white" />
                </button>
            </>
        )
    }

    function debugView() {
        return (
            <div className="bg-gray-200 p-4 rounded-2xl">
                <h1 className="text-2xl">Output:</h1>
                <code>
                    {JSON.stringify(result, null, 2)}
                </code>
            </div>
        )
    }

    return (
        <div className="flex flex-row w-full">
            <div className="flex-1 flex flex-col items-center w-full max-w-md mx-auto">
                <div
                    ref={previewRef}
                    className="relative w-full aspect-[3/4] bg-zinc-900 rounded-2xl overflow-hidden border border-zinc-800 shadow-2xl"
                >
                    <video
                        ref={videoRef}
                        autoPlay
                        playsInline
                        muted
                        className={`w-full h-full object-cover transition-opacity duration-500 ${capturedImageUrl || !isScanning ? 'opacity-0' : 'opacity-100'
                            }`}
                    />

                    {capturedImageUrl && (
                        <img
                            src={capturedImageUrl}
                            alt="Captured bag for verification"
                            className="absolute inset-0 w-full h-full object-cover"
                        />
                    )}

                    {/* Hidden canvas for processing */}
                    <canvas ref={canvasRef} className="hidden" />

                    <canvas
                        ref={overlayCanvasRef}
                        className={`absolute inset-0 w-full h-full pointer-events-none ${isScanning ? 'opacity-100' : 'opacity-0'}`}
                        aria-hidden
                    />

                    {isScanning && scanningView()}

                    {debugView()}

                    {!isScanning && !error && !capturedImageUrl && idleView()}

                    {!isScanning && !error && capturedImageUrl && captureSuccessView()}

                    {error && errorView(error)}
                </div>
            </div>

            <div className="flex-1 max-w-xl">
                {debugView()}
            </div>
        </div>
    );
};