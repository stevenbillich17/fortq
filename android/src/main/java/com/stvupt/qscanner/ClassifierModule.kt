package com.stvupt.qscanner

import android.content.Context
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch

/**
 * Self-contained Android entry point for toxic-message classification.
 *
 * The host application supplies a text string and a result callback; the module
 * embeds the text on-device, queries the cloud classifier, and invokes the
 * callback with the boolean verdict (true = toxic). A single exception handler
 * can be registered to receive any failure from the embedding or network stages;
 * when none is set, the failure is rethrown on the worker coroutine.
 *
 * The module owns no UI and performs no message capture: obtaining the text to
 * classify is the responsibility of the host. This keeps the module embeddable
 * in any application.
 *
 * Usage:
 *   val module = ClassifierModule(context, "distilbert_onnx", "https://…/predict")
 *   module.setErrorHandler { e -> Log.e("host", "classification failed", e) }
 *   module.classify("some message") { isToxic -> /* react */ }
 *
 * Threading: callbacks are invoked on a background dispatcher. A host that
 * touches the UI from the callback must marshal to the main thread itself.
 */
class ClassifierModule(
    context: Context,
    modelName: String,
    cloudEndpoint: String,
    private val scope: CoroutineScope = CoroutineScope(Dispatchers.Default + SupervisorJob())
) {
    /** Result sink: receives the binary verdict once classification completes. */
    fun interface ResultCallback { fun onResult(isToxic: Boolean) }

    /** Optional failure sink for embedding or network errors. */
    fun interface ErrorHandler { fun onError(error: Throwable) }

    private val pipeline = QClassifierPipeline(context, modelName, cloudEndpoint)

    @Volatile
    private var errorHandler: ErrorHandler? = null

    fun setErrorHandler(handler: ErrorHandler) {
        errorHandler = handler
    }

    /**
     * Classify [text] and deliver the boolean verdict to [callback].
     * Returns immediately; the work runs on [scope].
     */
    fun classify(text: String, callback: ResultCallback) {
        scope.launch {
            try {
                val result = pipeline.classify(text)
                callback.onResult(result.label)
            } catch (e: Throwable) {
                val handler = errorHandler
                if (handler != null) handler.onError(e) else throw e
            }
        }
    }

    /** Cancel any in-flight work; the module must not be used after this. */
    fun close() {
        scope.cancel()
    }
}
