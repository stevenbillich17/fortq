package com.stvupt.qscanner

import android.content.Context
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope

/**
 * Full end-to-end pipeline: text → on-device embedding → cloud VQC → bool prediction.
 *
 * Usage:
 *   val pipeline = QClassifierPipeline(context, modelName = "distilbert_onnx", cloudEndpoint = "https://…")
 *   val result: PredictionResult = pipeline.classify("some message")
 *   println(result.label)         // true / false
 *   println(result.confidence)    // 0.0 – 1.0
 *   println(result.latencyMs)     // cloud round-trip ms
 *
 * Adding a new model: add one line to ModelRegistry.kt and pass the name here.
 * Adding a new cloud endpoint: pass a different cloudEndpoint string — no code changes needed.
 */
class QClassifierPipeline(
    context: Context,
    modelName: String,
    cloudEndpoint: String
) {
    private val classifier = CloudClassifier(cloudEndpoint)

    init {
        EmbeddingModule.initialize(context, modelName)
    }

    suspend fun classify(text: String): CloudClassifier.PredictionResult {
        val embedding = EmbeddingModule.embed(text)
        return classifier.predictWithConfidence(embedding)
    }

    // Embeddings are computed sequentially (single device, memory constrained).
    // HTTP requests are fired concurrently once all embeddings are ready.
    suspend fun classifyBatch(texts: List<String>): List<CloudClassifier.PredictionResult> =
        coroutineScope {
            val embeddings = texts.map { EmbeddingModule.embed(it) }
            embeddings.map { embedding -> async { classifier.predictWithConfidence(embedding) } }.awaitAll()
        }
}
