package com.stvupt.qscanner

enum class TokenizerType { WORD_PIECE, BYTE_LEVEL_BPE }

data class ModelSpec(
    val name: String,
    val assetDir: String,
    val modelFileName: String = "model.onnx",
    val tokenizerType: TokenizerType = TokenizerType.WORD_PIECE
) {
    val modelAssetPath: String = "$assetDir/$modelFileName"
    val vocabAssetPath: String = "$assetDir/vocab.txt"
    val tokenizerJsonAssetPath: String = "$assetDir/tokenizer.json"
}

object ModelRegistry {
    private fun wp(name: String, dir: String, model: String = "model.onnx") =
        ModelSpec(name, dir, model, TokenizerType.WORD_PIECE)

    private fun bpe(name: String, dir: String, model: String = "model.onnx") =
        ModelSpec(name, dir, model, TokenizerType.BYTE_LEVEL_BPE)

    private val _models: MutableList<ModelSpec> = mutableListOf(
        // Full-precision ONNX exports — WordPiece, vocab.txt present
        wp("all_minilm_l6_v2_onnx",      "all_minilm_l6_v2_onnx"),
        wp("bge_small_en_v15_onnx",      "bge_small_en_v15_onnx"),
        wp("distilbert_onnx",            "distilbert_onnx"),
        wp("e5_small_v2_onnx",           "e5_small_v2_onnx"),
        wp("gte_small_onnx",             "gte_small_onnx"),
        wp("mobilebert_onnx",            "mobilebert_onnx"),
        wp("tinybert_onnx",              "tinybert_onnx"),
        // INT8-quantized ONNX — WordPiece, model_quantized.onnx
        wp("bge_small_en_v15_int8_onnx", "bge_small_en_v15_int8_onnx", "model_quantized.onnx"),
        wp("e5_small_v2_int8_onnx",      "e5_small_v2_int8_onnx",      "model_quantized.onnx"),
        // WordPiece tokenizer but vocab.txt absent — extracted from tokenizer.json at runtime
        wp("gte_small_quant_onnx",       "gte_small_quant_onnx"),
        // Byte-level BPE (Llama-3 / GPT-4 tokenizer style)
        bpe("jina_v5_nano_class_onnx",   "jina_v5_nano_class_onnx"),
        bpe("jina_v5_nano_int8_onnx",    "jina_v5_nano_int8_onnx"),
        bpe("jina_v5_nano_onnx",         "jina_v5_nano_onnx"),
    )

    val models: List<ModelSpec> get() = _models

    fun addModel(spec: ModelSpec) { _models.add(spec) }
}
