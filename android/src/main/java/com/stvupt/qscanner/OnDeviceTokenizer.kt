package com.stvupt.qscanner

interface OnDeviceTokenizer {
    fun tokenize(text: String, maxLen: Int = 512): LongArray
}
