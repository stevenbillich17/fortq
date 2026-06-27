package com.stvupt.qscanner

import android.content.Context
import android.util.Log

class MessagePipeline(context: Context) {
    private val tokenizer = Tokenizer(context)
    private val embedder = Embedder(context)
    private val sender = PlaceholderCloudSender()

    suspend fun process(message: String) {
        process("<unknown>", message)
    }

    suspend fun process(contact: String, message: String) {
        try {
            val inputIds = tokenizer.tokenize(message)
            val attentionMask = LongArray(inputIds.size) { 1L }
            val embedding = embedder.embed(inputIds, attentionMask)
            sender.send(embedding, contact, message)
        } catch (e: Exception) {
            Log.e(TAG, "Pipeline failed: ${e.message}")
        }
    }

    companion object {
        private const val TAG = "MessagePipeline"
    }
}
