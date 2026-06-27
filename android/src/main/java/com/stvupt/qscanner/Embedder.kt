package com.stvupt.qscanner

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.util.Log
import java.io.Closeable
import java.io.File
import java.nio.LongBuffer
import kotlin.random.Random

class Embedder(
    private val context: Context,
    private val modelAssetPath: String = DEFAULT_MODEL_ASSET
) : Closeable {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession? by lazy { loadSession() }

    private fun loadSession(): OrtSession? = try {
        val modelFile = File(context.filesDir, modelAssetPath)
        modelFile.parentFile?.mkdirs()
        if (!modelFile.exists()) {
            // Stream asset to internal storage with a small buffer — avoids 250 MB heap spike
            context.assets.open(modelAssetPath).use { it.copyTo(modelFile.outputStream()) }
        }
        // Some models use split ONNX format: model.onnx references model.onnx.data for weights.
        // ORT looks for the .data file in the same directory as the .onnx file, so copy it too.
        val dataFile = File(context.filesDir, "$modelAssetPath.data")
        if (!dataFile.exists()) {
            try {
                context.assets.open("$modelAssetPath.data").use { it.copyTo(dataFile.outputStream()) }
            } catch (e: Exception) {
                // No external data file — self-contained model, skip silently
            }
        }
        // Load by path so ONNX Runtime can memory-map the file natively
        env.createSession(modelFile.absolutePath, OrtSession.SessionOptions())
    } catch (e: Exception) {
        Log.w(TAG, "Failed to load model at $modelAssetPath: ${e.message}")
        null
    }

    fun embed(inputIds: LongArray, attentionMask: LongArray): FloatArray {
        val s = session ?: return randomEmbedding()
        return try {
            val shape = longArrayOf(1, inputIds.size.toLong())
            val tokenTypeIds = LongArray(inputIds.size) { 0L }
            OnnxTensor.createTensor(env, LongBuffer.wrap(inputIds), shape).use { idsTensor ->
                OnnxTensor.createTensor(env, LongBuffer.wrap(attentionMask), shape).use { maskTensor ->
                    OnnxTensor.createTensor(env, LongBuffer.wrap(tokenTypeIds), shape).use { typeTensor ->
                        // Only pass inputs the model actually declares — avoids errors on DistilBERT
                        // (no token_type_ids) and ensures BERT-family models get all three inputs.
                        val inputNames = s.inputInfo.keys
                        val inputs = mapOf(
                            "input_ids" to idsTensor,
                            "attention_mask" to maskTensor,
                            "token_type_ids" to typeTensor
                        ).filterKeys { it in inputNames }
                        s.run(inputs).use { result ->
                            val outputKey = PREFERRED_OUTPUT_NAMES.firstOrNull { result.get(it).isPresent }
                                ?: s.outputInfo.keys.firstOrNull()
                                ?: return@use randomEmbedding()
                            val tensor = result.get(outputKey).get() as? OnnxTensor
                                ?: return@use randomEmbedding()
                            val dims = tensor.info.shape
                            val hiddenSize = dims.getOrNull(dims.size - 1)?.toInt()?.takeIf { it > 0 }
                                ?: DEFAULT_HIDDEN_SIZE
                            val buf = tensor.floatBuffer
                            val outSize = minOf(hiddenSize, buf.remaining())
                            FloatArray(outSize).also { buf.get(it, 0, outSize) }
                        }
                    }
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "Inference error: ${e.message}")
            randomEmbedding()
        }
    }

    fun isModelLoaded(): Boolean = session != null

    override fun close() {
        session?.close()
    }

    private fun randomEmbedding() = FloatArray(DEFAULT_HIDDEN_SIZE) { Random.nextFloat() * 0.02f }

    companion object {
        private const val TAG = "DistilBertEmbedder"
        private const val DEFAULT_MODEL_ASSET = "distilbert/model.onnx"
        private const val DEFAULT_HIDDEN_SIZE = 768
        private val PREFERRED_OUTPUT_NAMES = listOf(
            "last_hidden_state", "sentence_embedding", "pooler_output", "token_embeddings"
        )
    }
}
