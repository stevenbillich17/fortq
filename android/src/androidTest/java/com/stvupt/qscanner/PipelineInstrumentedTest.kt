package com.stvupt.qscanner

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import kotlin.math.sqrt

@RunWith(AndroidJUnit4::class)
class PipelineInstrumentedTest {

    companion object {
        private const val TAG = "EmbeddingTest"
    }

    private val ctx by lazy {
        InstrumentationRegistry.getInstrumentation().targetContext
    }

    // ── BertTokenizer ──────────────────────────────────────────────────────────

    @Test
    fun tokenizer_wrapsWithClsAndSep() {
        val tokenizer = Tokenizer(ctx)
        val ids = tokenizer.tokenize("Hello world")

        assertEquals("first token must be [CLS]=101", 101L, ids.first())
        assertEquals("last token must be [SEP]=102", 102L, ids.last())
        assertTrue("must have at least CLS + 1 token + SEP", ids.size >= 3)
    }

    @Test
    fun tokenizer_respectsMaxLen() {
        val tokenizer = Tokenizer(ctx)
        val longText = "word ".repeat(600)
        val ids = tokenizer.tokenize(longText, maxLen = 128)

        assertTrue("output must not exceed maxLen", ids.size <= 128)
        assertEquals("first token must still be [CLS]", 101L, ids.first())
        assertEquals("last token must still be [SEP]", 102L, ids.last())
    }

    @Test
    fun tokenizer_emptyStringGivesClsSep() {
        val tokenizer = Tokenizer(ctx)
        val ids = tokenizer.tokenize("")

        assertEquals("empty input: [CLS, SEP] only", 2, ids.size)
        assertEquals(101L, ids[0])
        assertEquals(102L, ids[1])
    }

    // ── DistilBertEmbedder ────────────────────────────────────────────────────

    @Test
    fun embedder_outputIs768Dims() {
        val embedder = Embedder(ctx)
        val inputIds = longArrayOf(101, 7592, 1010, 102)   // [CLS] hello , [SEP]
        val mask     = LongArray(inputIds.size) { 1L }

        val embedding = embedder.embed(inputIds, mask)

        assertEquals("embedding must be 768-dimensional", Embedder.HIDDEN_SIZE, embedding.size)
    }

    @Test
    fun embedder_vectorIsNonZero() {
        val embedder = Embedder(ctx)
        val inputIds = longArrayOf(101, 7592, 102)
        val mask     = LongArray(inputIds.size) { 1L }

        val embedding = embedder.embed(inputIds, mask)
        val norm = sqrt(embedding.fold(0.0) { acc, v -> acc + v * v })

        assertTrue("embedding norm must be > 0", norm > 0.0)
    }

    @Test
    fun embedder_logEmbeddings() {
        val tokenizer = Tokenizer(ctx)
        val embedder  = Embedder(ctx)

        val sentences = listOf(
            "Hello world",
            "WhatsApp message classifier",
            "Buy one get one free, limited offer!"
        )

        for (text in sentences) {
            val inputIds = tokenizer.tokenize(text)
            val mask     = LongArray(inputIds.size) { 1L }
            val emb      = embedder.embed(inputIds, mask)

            val norm = sqrt(emb.fold(0.0) { acc, v -> acc + v * v })
            val first8 = emb.take(8).joinToString { "%.4f".format(it) }
            val last8  = emb.takeLast(8).joinToString { "%.4f".format(it) }

            Log.i(TAG, "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
            Log.i(TAG, "text   : \"$text\"")
            Log.i(TAG, "tokens : ${inputIds.toList()}")
            Log.i(TAG, "dims   : ${emb.size}  norm: ${"%.6f".format(norm)}")
            Log.i(TAG, "first8 : [$first8]")
            Log.i(TAG, "last8  : [$last8]")
        }
    }

    // ── MessagePipeline (end-to-end) ──────────────────────────────────────────

    @Test
    fun pipeline_processCompletesWithoutException() = runBlocking {
        val pipeline = MessagePipeline(ctx)
        // If this throws, the test fails; we're verifying the full chain runs clean
        pipeline.process("Hello, this is a test message from the QScanner pipeline.")
    }

    @Test
    fun pipeline_processShortMessage() = runBlocking {
        MessagePipeline(ctx).process("Hi")
    }

    @Test
    fun pipeline_processUnicodeMessage() = runBlocking {
        MessagePipeline(ctx).process("Привет мир 🌍 こんにちは")
    }
}
