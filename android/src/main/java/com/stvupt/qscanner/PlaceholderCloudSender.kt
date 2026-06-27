package com.stvupt.qscanner

import android.util.Log
import kotlinx.coroutines.delay
import kotlin.math.sqrt

class PlaceholderCloudSender {

    suspend fun send(embedding: FloatArray, contact: String, messageText: String): Boolean {
        delay(SIMULATED_LATENCY_MS)
        val norm = sqrt(embedding.fold(0f) { acc, v -> acc + v * v }.toDouble()).toFloat()
        Log.i(TAG, "SEND contact=\"${contact}\" msg=\"${messageText.take(60)}\" norm=${"%.4f".format(norm)} dims=${embedding.size}")
        // TODO: replace with real OkHttp POST to classification endpoint, include contact metadata
        return true
    }

    companion object {
        private const val TAG = "CloudSender"
        private const val SIMULATED_LATENCY_MS = 200L
    }
}
