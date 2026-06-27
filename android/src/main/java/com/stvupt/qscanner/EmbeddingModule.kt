package com.stvupt.qscanner

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * Singleton entry point for on-device text embedding.
 *
 * Usage:
 *   EmbeddingModule.initialize(context, "distilbert_onnx")
 *   val vec: FloatArray = EmbeddingModule.embed("some text")
 *
 * Call initialize() once (e.g., in Application.onCreate or before first embed() call).
 * The ORT session is kept open across calls; call release() when the app is done.
 */
object EmbeddingModule {
    @Volatile private var currentContext: Context? = null
    @Volatile private var currentSpec: ModelSpec? = null
    @Volatile private var currentTokenizer: OnDeviceTokenizer? = null
    @Volatile private var currentEmbedder: Embedder? = null

    @Synchronized
    fun initialize(context: Context, modelName: String) {
        currentEmbedder?.close()
        val spec = ModelRegistry.models.find { it.name == modelName }
            ?: throw IllegalArgumentException(
                "Unknown model '$modelName'. Available: ${ModelRegistry.models.map { it.name }}"
            )
        val appCtx = context.applicationContext
        val tokenizer: OnDeviceTokenizer = when (spec.tokenizerType) {
            TokenizerType.WORD_PIECE -> Tokenizer(appCtx, spec.vocabAssetPath)
            TokenizerType.BYTE_LEVEL_BPE -> ByteLevelBpeTokenizer(appCtx, spec.tokenizerJsonAssetPath)
        }
        currentContext = appCtx
        currentSpec = spec
        currentTokenizer = tokenizer
        currentEmbedder = Embedder(appCtx, spec.modelAssetPath)
    }

    suspend fun embed(text: String): FloatArray = withContext(Dispatchers.Default) {
        val embedder = synchronized(this@EmbeddingModule) { currentEmbedder }
            ?: error("EmbeddingModule not initialized. Call initialize() first.")
        val tokenizer = synchronized(this@EmbeddingModule) { currentTokenizer }
            ?: error("EmbeddingModule not initialized. Call initialize() first.")
        val ids = tokenizer.tokenize(text)
        val mask = LongArray(ids.size) { 1L }
        embedder.embed(ids, mask)
    }

    fun listAvailableModels(): List<String> = ModelRegistry.models.map { it.name }

    fun addModel(spec: ModelSpec) = ModelRegistry.addModel(spec)

    @Synchronized
    fun release() {
        currentEmbedder?.close()
        currentEmbedder = null
        currentTokenizer = null
        currentSpec = null
        currentContext = null
    }
}
