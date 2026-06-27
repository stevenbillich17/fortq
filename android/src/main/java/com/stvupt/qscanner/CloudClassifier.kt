package com.stvupt.qscanner

import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import java.util.concurrent.TimeUnit

/**
 * Sends an embedding vector to the VQC cloud endpoint and returns a binary prediction.
 *
 * Expected request:  POST endpointUrl  body: {"embedding": [f1, f2, ...]}
 * Expected response: {"label": 0|1, "confidence": 0.0-1.0}
 *
 * Retries up to 3 times with exponential back-off (1 s, 2 s, 4 s).
 */
class CloudClassifier(private val endpointUrl: String) {
    data class PredictionResult(
        val label: Boolean,
        val confidence: Float,
        val latencyMs: Long
    )

    private val client = OkHttpClient.Builder()
        .connectTimeout(10, TimeUnit.SECONDS)
        .readTimeout(30, TimeUnit.SECONDS)
        .build()

    private val jsonMediaType = "application/json; charset=utf-8".toMediaType()

    suspend fun predict(embedding: FloatArray): Boolean =
        predictWithConfidence(embedding).label

    suspend fun predictWithConfidence(embedding: FloatArray): PredictionResult =
        withContext(Dispatchers.IO) {
            var lastException: Exception? = null
            for (attempt in 1..MAX_RETRIES) {
                try {
                    return@withContext doRequest(embedding)
                } catch (e: Exception) {
                    lastException = e
                    Log.w(TAG, "Attempt $attempt/$MAX_RETRIES failed: ${e.message}")
                    if (attempt < MAX_RETRIES) delay(BACKOFF_MS shl (attempt - 1))
                }
            }
            throw lastException ?: IllegalStateException("All retries exhausted")
        }

    private fun doRequest(embedding: FloatArray): PredictionResult {
        val body = buildJsonBody(embedding).toRequestBody(jsonMediaType)
        val request = Request.Builder().url(endpointUrl).post(body).build()
        val start = System.currentTimeMillis()
        client.newCall(request).execute().use { response ->
            val latencyMs = System.currentTimeMillis() - start
            if (!response.isSuccessful) {
                throw IllegalStateException("HTTP ${response.code} from $endpointUrl")
            }
            val responseBody = response.body?.string()
                ?: throw IllegalStateException("Empty response body from $endpointUrl")
            return parseResponse(responseBody, latencyMs)
        }
    }

    private fun buildJsonBody(embedding: FloatArray): String {
        val values = embedding.joinToString(",") { "%.6f".format(it) }
        return "{\"embedding\":[$values]}"
    }

    private fun parseResponse(json: String, latencyMs: Long): PredictionResult {
        val label = Regex("\"label\"\\s*:\\s*(\\d+)").find(json)
            ?.groupValues?.get(1)?.toIntOrNull()
            ?: throw IllegalStateException("Missing 'label' field in response: $json")
        val confidence = Regex("\"confidence\"\\s*:\\s*([0-9.eE+\\-]+)").find(json)
            ?.groupValues?.get(1)?.toFloatOrNull() ?: 1.0f
        return PredictionResult(label == 1, confidence, latencyMs)
    }

    companion object {
        private const val TAG = "CloudClassifier"
        private const val MAX_RETRIES = 3
        private const val BACKOFF_MS = 1000L
    }
}
