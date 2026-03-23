import * as ort from 'onnxruntime-web';


ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.24.3/dist/';


// ── Result types — mirrors server-side verify-image.service.ts ───────────────
// Three states matching Python checker v2:
//   VISIBLE     – bag found, confidence AND area gates pass
//   NOT_VISIBLE – bag found but below one of the gates
//   NO_BAG      – nothing detected above the minimum score floor
export type BagStatus = 'VISIBLE' | 'NOT_VISIBLE' | 'NO_BAG';


export interface DetectionResult {
    success: boolean;
    status: BagStatus;
    /** Backwards-compatible alias: true only when status === 'VISIBLE' */
    verified: boolean;
    confidence: string;
    /** [x1,y1,x2,y2] in the coordinate space of the canvas passed to runInference.
     *  Empty array when status === 'NO_BAG'. */
    box: number[];
    debugImage?: string;
}


// ── Thresholds (must stay in sync with server verify-image.service.ts) ───────
const MIN_DETECTION_CONF = 0.5;  // YOLO score floor
const MIN_AREA_RATIO = 0.10; // bbox must cover >= 10 % of 640×640 frame


const MODEL_WIDTH = 640;
const MODEL_HEIGHT = 640;
const NUM_ANCHORS = 8400;
const NUM_ROWS = 5; // cx, cy, w, h, score


class ONNXService {
    private session: ort.InferenceSession | null = null;
    private readonly modelPath = '/best.onnx';


    async loadModel(): Promise<void> {
        try {
            this.session = await ort.InferenceSession.create(this.modelPath, {
                executionProviders: ['wasm'],
            });
            console.log('Model loaded (wasm)');
        } catch {
            console.warn('wasm failed, trying webgl…');
            this.session = await ort.InferenceSession.create(this.modelPath, {
                executionProviders: ['webgl'],
            });
            console.log('Model loaded (webgl)');
        }
    }


    /**
     * Run detection on a canvas (works for both images and video frames).
     * The canvas may be any resolution — it is internally resized to 640×640.
     */
    async runInference(
        canvas: HTMLCanvasElement,
        drawDebug = false,
    ): Promise<DetectionResult> {
        if (!this.session) throw new Error('Model not loaded. Call loadModel() first.');


        // ── Step 1: Resize source canvas → 640×640 ───────────────────────────────
        const resizeCanvas = document.createElement('canvas');
        resizeCanvas.width = MODEL_WIDTH;
        resizeCanvas.height = MODEL_HEIGHT;
        const resizeCtx = resizeCanvas.getContext('2d');
        if (!resizeCtx) throw new Error('Could not get resize canvas context');
        resizeCtx.drawImage(canvas, 0, 0, MODEL_WIDTH, MODEL_HEIGHT);


        // ── Step 2: Read pixels — Canvas gives RGBA (4 bytes per pixel) ──────────
        const { data } = resizeCtx.getImageData(0, 0, MODEL_WIDTH, MODEL_HEIGHT);
        // data layout: [R,G,B,A, R,G,B,A, ...] — stride is 4, not 3


        // ── Step 3: RGBA HWC → RGB CHW, normalise to [0, 1] ─────────────────────
        const pixelCount = MODEL_WIDTH * MODEL_HEIGHT;
        const floatData = new Float32Array(3 * pixelCount);
        for (let i = 0; i < pixelCount; i++) {
            floatData[0 * pixelCount + i] = data[i * 4 + 0]! / 255.0; // R plane
            floatData[1 * pixelCount + i] = data[i * 4 + 1]! / 255.0; // G plane
            floatData[2 * pixelCount + i] = data[i * 4 + 2]! / 255.0; // B plane
            // data[i * 4 + 3] = Alpha — intentionally skipped
        }


        // ── Step 4: ONNX inference ────────────────────────────────────────────────
        const inputTensor = new ort.Tensor('float32', floatData, [1, 3, MODEL_WIDTH, MODEL_HEIGHT]);
        const outputs = await this.session.run({
            [this.session.inputNames[0]!]: inputTensor,
        });
        const outputData = outputs[this.session.outputNames[0]!]?.data as Float32Array;


        // ── Step 5: Sanity-check output shape ─────────────────────────────────────
        // YOLOv8 [1, 5, 8400] stored row-major → flat length must be 42 000.
        // If this throws, the exported model has a different shape and the index
        // math below would silently produce wrong values.
        if (outputData.length !== NUM_ROWS * NUM_ANCHORS) {
            throw new Error(
                `Unexpected ONNX output length ${outputData.length}. ` +
                `Expected ${NUM_ROWS * NUM_ANCHORS} (${NUM_ROWS} rows × ${NUM_ANCHORS} anchors).`,
            );
        }


        // ── Step 6: Find best anchor ──────────────────────────────────────────────
        let bestScore = 0;
        let bestIdx = -1;
        for (let i = 0; i < NUM_ANCHORS; i++) {
            const score = outputData[4 * NUM_ANCHORS + i] ?? 0;
            if (score > bestScore) {
                bestScore = score;
                bestIdx = i;
            }
        }


        // ── Step 7: Confidence gate ───────────────────────────────────────────────
        if (bestIdx === -1 || bestScore < MIN_DETECTION_CONF) {
            return {
                success: true,
                status: 'NO_BAG',
                verified: false,
                confidence: `${Math.round(bestScore * 100)}%`,
                box: [], // no credible detection — callers must check box.length > 0
            };
        }


        // ── Step 8: Decode box from winning anchor ────────────────────────────────
        const bestCx = outputData[0 * NUM_ANCHORS + bestIdx] ?? 0;
        const bestCy = outputData[1 * NUM_ANCHORS + bestIdx] ?? 0;
        const bestW = outputData[2 * NUM_ANCHORS + bestIdx] ?? 0;
        const bestH = outputData[3 * NUM_ANCHORS + bestIdx] ?? 0;


        const x1 = bestCx - bestW / 2;
        const y1 = bestCy - bestH / 2;
        const x2 = bestCx + bestW / 2;
        const y2 = bestCy + bestH / 2;


        // ── Step 9: Area gate ─────────────────────────────────────────────────────
        // Prevents a tiny high-confidence debris box from counting as a verified bag.
        const areaRatio = (bestW * bestH) / (MODEL_WIDTH * MODEL_HEIGHT);
        if (areaRatio < MIN_AREA_RATIO) {
            return {
                success: true,
                status: 'NOT_VISIBLE',
                verified: false,
                confidence: `${Math.round(bestScore * 100)}%`,
                box: [x1, y1, x2, y2],
            };
        }


        // ── Step 10: Both gates passed ────────────────────────────────────────────
        const status: BagStatus = 'VISIBLE';


        if (!drawDebug) {
            return {
                success: true,
                status,
                verified: true,
                confidence: `${Math.round(bestScore * 100)}%`,
                box: [x1, y1, x2, y2],
            };
        }


        // ── Step 11 (debug only): Draw overlay on 640×640 canvas ─────────────────
        const debugCanvas = document.createElement('canvas');
        debugCanvas.width = MODEL_WIDTH;
        debugCanvas.height = MODEL_HEIGHT;
        const debugCtx = debugCanvas.getContext('2d');
        let debugImage: string | undefined;
        if (debugCtx) {
            debugCtx.drawImage(resizeCanvas, 0, 0);
            const color = 'rgba(34, 197, 94, 0.95)';
            debugCtx.strokeStyle = color;
            debugCtx.lineWidth = 3;
            debugCtx.strokeRect(x1, y1, bestW, bestH);
            debugCtx.fillStyle = color;
            debugCtx.font = 'bold 16px system-ui, sans-serif';
            debugCtx.fillText(
                `${(bestScore * 100).toFixed(0)}%  area:${(areaRatio * 100).toFixed(0)}%`,
                x1 + 4,
                Math.max(y1 - 6, 18),
            );
            debugImage = debugCanvas.toDataURL('image/jpeg', 0.85);
        }


        return {
            success: true,
            status,
            verified: true,
            confidence: `${Math.round(bestScore * 100)}%`,
            box: [x1, y1, x2, y2],
            ...(debugImage !== undefined && { debugImage }),
        };
    }


    /**
     * Convenience method for a requestAnimationFrame loop.
     * Runs detection on the current video frame and draws the result onto an
     * overlay canvas that sits on top of the video element.
     *
     * The returned box is scaled to overlayCanvas display coordinates.
     * box is an empty array when status === 'NO_BAG'.
     */
    async detectOnVideoFrame(
        videoEl: HTMLVideoElement,
        overlayCanvas: HTMLCanvasElement,
    ): Promise<DetectionResult> {
        // Capture current video frame
        const frameCanvas = document.createElement('canvas');
        frameCanvas.width = videoEl.videoWidth;
        frameCanvas.height = videoEl.videoHeight;
        const frameCtx = frameCanvas.getContext('2d');
        if (!frameCtx) throw new Error('Could not get frame canvas context');
        frameCtx.drawImage(videoEl, 0, 0);


        // Run detection (result box is in 640×640 space)
        const result = await this.runInference(frameCanvas);


        const overlayCtx = overlayCanvas.getContext('2d');
        if (!overlayCtx) return result;


        overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);


        // Only draw and scale when there is a real box
        if (result.status === 'NO_BAG' || result.box.length === 0) {
            return result; // box stays [] — callers should not try to use it
        }


        const scaleX = overlayCanvas.width / MODEL_WIDTH;
        const scaleY = overlayCanvas.height / MODEL_HEIGHT;
        const [rx1 = 0, ry1 = 0, rx2 = 0, ry2 = 0] = result.box;
        const sx1 = rx1 * scaleX;
        const sy1 = ry1 * scaleY;
        const sx2 = rx2 * scaleX;
        const sy2 = ry2 * scaleY;


        // Green for VISIBLE, red for NOT_VISIBLE (bag found but too small / bad conf)
        const color = result.status === 'VISIBLE'
            ? 'rgba(34, 197, 94, 0.95)'
            : 'rgba(239, 68, 68, 0.95)';


        overlayCtx.strokeStyle = color;
        overlayCtx.lineWidth = 3;
        overlayCtx.strokeRect(sx1, sy1, sx2 - sx1, sy2 - sy1);
        overlayCtx.fillStyle = color;
        overlayCtx.font = 'bold 16px system-ui, sans-serif';
        overlayCtx.fillText(
            `${result.confidence} [${result.status}]`,
            sx1 + 4,
            Math.max(sy1 - 6, 18),
        );


        return { ...result, box: [sx1, sy1, sx2, sy2] };
    }
}


export const onnxService = new ONNXService();
