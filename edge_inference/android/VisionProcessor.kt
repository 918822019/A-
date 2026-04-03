package ai.mlc.mlcchat

import android.graphics.Bitmap
import android.util.Log
import java.nio.ByteBuffer
import java.nio.ByteOrder

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession

/**
 * Runs Qwen3-VL vision tower + projector via ONNX Runtime on Android.
 *
 * Pipeline: Bitmap → preprocess → patches [seq_len, 1536]
 *         → vision_tower.onnx → [seq_len, 1024]
 *         → projector_resampler.onnx → [merged_seq_len, 2048]
 *
 * The output embedding is sent to MLC-LLM as PrecomputedEmbeddingData.
 */
class VisionProcessor(
    private val visionModelPath: String,
    private val projectorModelPath: String
) {
    companion object {
        private const val TAG = "VisionProcessor"

        // Qwen3-VL config from preprocessor_config.json
        private const val PATCH_SIZE = 16
        private const val TEMPORAL_PATCH_SIZE = 2
        private const val SPATIAL_MERGE_SIZE = 2
        private const val IN_CHANNELS = 3
        private const val IMAGE_MEAN = 0.5f
        private const val IMAGE_STD = 0.5f

        // Must match ONNX export grid: --t 2 --h 8 --w 8
        private const val GRID_T = 2
        private const val GRID_H = 8
        private const val GRID_W = 8
        private const val TARGET_H = GRID_H * PATCH_SIZE  // 128
        private const val TARGET_W = GRID_W * PATCH_SIZE  // 128
        private const val SEQ_LEN = GRID_T * GRID_H * GRID_W  // 128
        private const val PATCH_DIM = TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE * IN_CHANNELS  // 1536

        // After spatial merge: SEQ_LEN / spatial_merge_size^2
        private const val EMBED_SIZE = SEQ_LEN / (SPATIAL_MERGE_SIZE * SPATIAL_MERGE_SIZE)  // 32

        // Text backbone hidden size
        const val HIDDEN_SIZE = 2048
    }

    private val ortEnv: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var visionSession: OrtSession? = null
    private var projectorSession: OrtSession? = null

    fun load() {
        Log.i(TAG, "Loading vision tower: $visionModelPath")
        visionSession = ortEnv.createSession(visionModelPath)
        Log.i(TAG, "Loading projector: $projectorModelPath")
        projectorSession = ortEnv.createSession(projectorModelPath)
        Log.i(TAG, "ONNX sessions loaded")
    }

    fun close() {
        visionSession?.close()
        projectorSession?.close()
        visionSession = null
        projectorSession = null
    }

    /**
     * Process a bitmap and return the vision embedding as float16 bytes.
     * Returns (embedBytes, embedSize, hiddenSize).
     */
    fun process(bitmap: Bitmap): Triple<ByteArray, Int, Int> {
        val vs = requireNotNull(visionSession) { "Vision session not loaded" }
        val ps = requireNotNull(projectorSession) { "Projector session not loaded" }

        // 1. Resize and preprocess → float32 patches, then convert to float16
        val patchesF32 = preprocessImage(bitmap)
        val patchFp16 = float32ArrayToFloat16Buffer(patchesF32, SEQ_LEN, PATCH_DIM)

        // 2. Run vision tower (single input: hidden_states [SEQ_LEN, PATCH_DIM] float16)
        val visionInput = OnnxTensor.createTensor(ortEnv, patchFp16, longArrayOf(SEQ_LEN.toLong(), PATCH_DIM.toLong()), OnnxJavaType.FLOAT16)
        val visionResult = vs.run(mapOf("hidden_states" to visionInput))
        val visionOutTensor = visionResult[0] as OnnxTensor
        val visionOutBuf = visionOutTensor.byteBuffer.order(ByteOrder.LITTLE_ENDIAN)
        // vision output shape: [seq_len, 1024], float16, get actual dims from tensor info
        val visionShape = visionOutTensor.info.shape
        val visionRows = visionShape[0].toInt()
        val visionCols = visionShape[1].toInt()
        Log.i(TAG, "Vision tower output: [$visionRows, $visionCols] (float16)")
        visionInput.close()

        // 3. Run projector (single input: vision_hidden_states [seq_len, 1024] float16)
        // Copy vision output to a direct buffer for projector input
        val projInputBuf = ByteBuffer.allocateDirect(visionRows * visionCols * 2).order(ByteOrder.LITTLE_ENDIAN)
        visionOutBuf.rewind()
        projInputBuf.put(visionOutBuf)
        projInputBuf.rewind()
        val projectorInput = OnnxTensor.createTensor(ortEnv, projInputBuf, longArrayOf(visionRows.toLong(), visionCols.toLong()), OnnxJavaType.FLOAT16)
        val projectorResult = ps.run(mapOf("vision_hidden_states" to projectorInput))
        val projOutTensor = projectorResult[0] as OnnxTensor
        val projShape = projOutTensor.info.shape
        val actualEmbedSize = projShape[0].toInt()
        val actualHiddenSize = projShape[1].toInt()
        Log.i(TAG, "Projector output: [$actualEmbedSize, $actualHiddenSize] (float16)")
        projectorInput.close()

        // 4. Extract float16 bytes directly (already in float16 format)
        val projOutBuf = projOutTensor.byteBuffer.order(ByteOrder.LITTLE_ENDIAN)
        projOutBuf.rewind()
        val fp16Bytes = ByteArray(actualEmbedSize * actualHiddenSize * 2)
        projOutBuf.get(fp16Bytes)

        visionResult.close()
        projectorResult.close()

        return Triple(fp16Bytes, actualEmbedSize, actualHiddenSize)
    }

    /** Convert 2D float32 array to a direct ByteBuffer of float16 values */
    private fun float32ArrayToFloat16Buffer(data: Array<FloatArray>, rows: Int, cols: Int): ByteBuffer {
        val buf = ByteBuffer.allocateDirect(rows * cols * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (row in data) {
            for (v in row) {
                buf.putShort(floatToFloat16(v))
            }
        }
        buf.rewind()
        return buf
    }

    private fun preprocessImage(bitmap: Bitmap): Array<FloatArray> {
        // Resize to match ONNX export grid (8*16=128 per side)
        val scaled = Bitmap.createScaledBitmap(bitmap, TARGET_W, TARGET_H, true)

        val pixels = IntArray(TARGET_H * TARGET_W)
        scaled.getPixels(pixels, 0, TARGET_W, 0, 0, TARGET_W, TARGET_H)
        if (scaled !== bitmap) scaled.recycle()

        // Normalize: (pixel/255 - 0.5) / 0.5
        val channels = Array(IN_CHANNELS) { FloatArray(TARGET_H * TARGET_W) }
        for (i in pixels.indices) {
            val px = pixels[i]
            channels[0][i] = (((px shr 16) and 0xFF) / 255.0f - IMAGE_MEAN) / IMAGE_STD  // R
            channels[1][i] = (((px shr 8) and 0xFF) / 255.0f - IMAGE_MEAN) / IMAGE_STD   // G
            channels[2][i] = ((px and 0xFF) / 255.0f - IMAGE_MEAN) / IMAGE_STD            // B
        }

        // Create patches [SEQ_LEN, PATCH_DIM]
        // Patch ordering: t, h, w (matching export grid_thw = [2, 8, 8])
        // Within each patch: C, T, H, W layout (matches Conv3d reshape to [C, T, H, W])
        // For single image, all temporal frames/groups are identical.
        val patches = Array(SEQ_LEN) { FloatArray(PATCH_DIM) }

        for (t in 0 until GRID_T) {
            for (h in 0 until GRID_H) {
                for (w in 0 until GRID_W) {
                    val patchIdx = t * GRID_H * GRID_W + h * GRID_W + w
                    var innerIdx = 0
                    for (c in 0 until IN_CHANNELS) {
                        for (temp in 0 until TEMPORAL_PATCH_SIZE) {
                            for (row in 0 until PATCH_SIZE) {
                                for (col in 0 until PATCH_SIZE) {
                                    val py = h * PATCH_SIZE + row
                                    val px = w * PATCH_SIZE + col
                                    patches[patchIdx][innerIdx++] = channels[c][py * TARGET_W + px]
                                }
                            }
                        }
                    }
                }
            }
        }

        return patches
    }

    private fun floatToFloat16(value: Float): Short {
        val bits = java.lang.Float.floatToIntBits(value)
        val sign = (bits ushr 16) and 0x8000
        val exponent = ((bits ushr 23) and 0xFF) - 127 + 15
        val mantissa = bits and 0x7FFFFF

        return when {
            exponent <= 0 -> sign.toShort()  // Underflow to zero
            exponent >= 31 -> (sign or 0x7C00).toShort()  // Overflow to infinity
            else -> (sign or (exponent shl 10) or (mantissa ushr 13)).toShort()
        }
    }
}
