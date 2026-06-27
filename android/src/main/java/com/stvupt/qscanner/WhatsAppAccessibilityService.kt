package com.stvupt.qscanner

import android.accessibilityservice.AccessibilityService
import android.util.Log
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import android.graphics.Rect
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch

class WhatsAppAccessibilityService : AccessibilityService() {
    private val scope = CoroutineScope(Dispatchers.IO + SupervisorJob())
    private lateinit var pipeline: MessagePipeline
    // Collected incoming messages grouped by contact name (map: contactName -> set of messages)
    private val incomingMessagesByContact: MutableMap<String, MutableSet<String>> = mutableMapOf()

    override fun onServiceConnected() {
        super.onServiceConnected()
        pipeline = MessagePipeline(applicationContext)
        Log.i(TAG, "Service connected — firing smoke test")
        scope.launch { pipeline.process("[SMOKE TEST] accessibility service connected") }
        // Configuration is provided via res/xml/accessibility_service_config.xml (referenced in the manifest).
        Log.d(TAG, "Using XML accessibility-service configuration from res/xml/accessibility_service_config.xml")
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        val root = event?.source ?: rootInActiveWindow ?: return
        val pair = extractMessage(root) ?: return
        val (contact, messages) = pair
        // Only send to pipeline if we have a known contact
        if (contact.isBlank() || contact == "<unknown>") {
            Log.d(TAG, "Skipping messages without contact: $messages")
            return
        }
        //printFullNodeTree(root) // For debugging: print the entire node tree when we find messages
        for (message in messages) {
            scope.launch { pipeline.process(contact, message) }
        }
    }

    override fun onInterrupt() {
        Log.w(TAG, "Service interrupted")
    }

    // Placeholder — real impl walks WhatsApp's view hierarchy for message TextViews
    private fun extractMessage(@Suppress("UNUSED_PARAMETER") root: AccessibilityNodeInfo): Pair<String, List<String>>? {
        // Find current contact name for this conversation (use contact_name view id)
        fun findContactName(node: AccessibilityNodeInfo?): String? {
            var result: String? = null
            fun walk(n: AccessibilityNodeInfo?) {
                if (n == null || result != null) return
                try {
                    val vid = n.viewIdResourceName
                    if (vid != null && vid.contains("conversation_contact_name")) {
                        val txt = n.text?.toString()?.ifEmpty { null } ?: n.contentDescription?.toString()
                        if (!txt.isNullOrBlank()) {
                            result = txt
                            return
                        }
                    }
                } catch (_: Exception) { }
                for (i in 0 until (n?.childCount ?: 0)) {
                    val child = n?.getChild(i) ?: continue
                    try { walk(child) } finally { try { child.recycle() } catch (_: Exception) { } }
                }
            }
            walk(node)
            return result
        }

        val contactName = findContactName(root) ?: "<unknown>"
        val screenHalf = resources.displayMetrics.widthPixels / 2
        val newIncoming = mutableListOf<String>()

        fun traverse(node: AccessibilityNodeInfo?) {
            if (node == null) return
            try {
                val viewId = node.viewIdResourceName
                if (viewId != null && viewId.contains("message_text")) {
                    val text = node.text?.toString()?.ifEmpty { null } ?: node.contentDescription?.toString()
                    if (!text.isNullOrBlank()) {
                        val rect = Rect()
                        try { node.getBoundsInScreen(rect) } catch (_: Exception) { }
                        val centerX = (rect.left + rect.right) / 2
                        if (centerX < screenHalf) {
                            // Left side -> incoming message for current contact
                            val setForContact = incomingMessagesByContact.getOrPut(contactName) { mutableSetOf() }
                            if (setForContact.add(text)) {
                                Log.d(TAG, "[$contactName] Collected new incoming message: id=$viewId text=$text bounds=$rect")
                                newIncoming.add(text)
                            } else {
                                Log.d(TAG, "[$contactName] Seen incoming message (already present): text=$text")
                            }
                        } else {
                            Log.v(TAG, "Skipping outgoing message (right side): id=$viewId text=$text bounds=$rect")
                        }
                    }
                }
            } catch (_: Exception) { }

            for (i in 0 until node.childCount) {
                val child = node.getChild(i) ?: continue
                try { traverse(child) } finally { try { child.recycle() } catch (_: Exception) { } }
            }
        }

        traverse(root)
        return if (newIncoming.isEmpty()) null else Pair(contactName, newIncoming)
    }

    // Detailed printer: logs the entire accessibility node tree with many properties for each node.
    // Placed under extractMessage as requested.
    private fun printFullNodeTree(root: AccessibilityNodeInfo?) {
        val maxDepth = 15

        fun traverse(node: AccessibilityNodeInfo?, depth: Int) {
            if (node == null) return
            if (depth > maxDepth) return

            val indent = "  ".repeat(depth)
            val sb = StringBuilder()

            val className = node.className?.toString() ?: "<null>"
            val viewId = node.viewIdResourceName ?: "<no-id>"
            val pkg = node.packageName?.toString() ?: "<no-pkg>"
            val text = node.text?.toString()?.ifEmpty { null } ?: node.contentDescription?.toString()
            val rect = Rect()
            try { node.getBoundsInScreen(rect) } catch (_: Exception) { }

            sb.append("$indent node(depth=$depth): ")
            sb.append("class=$className ")
            sb.append("id=$viewId ")
            sb.append("pkg=$pkg ")
            sb.append("text=${text ?: "<none>"} ")
            sb.append("bounds=$rect ")
            sb.append("children=${node.childCount} ")
            sb.append("windowId=${node.windowId} ")
            sb.append("actions=${node.actions} ")
            sb.append("contentDescription=${node.contentDescription} ")

            // Common boolean properties
            sb.append("clickable=${node.isClickable} ")
            sb.append("longClickable=${node.isLongClickable} ")
            sb.append("focusable=${node.isFocusable} ")
            sb.append("focused=${node.isFocused} ")
            sb.append("enabled=${node.isEnabled} ")
            sb.append("password=${node.isPassword} ")
            sb.append("scrollable=${node.isScrollable} ")
            sb.append("visibleToUser=${node.isVisibleToUser} ")
            sb.append("accessibilityFocused=${node.isAccessibilityFocused} ")

            // Extras
            try {
                val extras = node.extras
                if (extras != null && !extras.isEmpty) {
                    sb.append("extrasKeys=${extras.keySet()} ")
                }
            } catch (_: Exception) { }

            // Reflective newer APIs
            try {
                val getActionList = node.javaClass.getMethod("getActionList")
                val actionsList = getActionList.invoke(node) as? List<*>
                if (!actionsList.isNullOrEmpty()) {
                    sb.append("actionList=[")
                    for (a in actionsList) {
                        if (a == null) continue
                        try {
                            val aaClass = a.javaClass
                            val idMethod = aaClass.getMethod("getId")
                            val labelMethod = aaClass.getMethod("getLabel")
                            val id = idMethod.invoke(a)
                            val label = labelMethod.invoke(a)
                            sb.append("(id=$id label=$label),")
                        } catch (_: Exception) {
                            sb.append(a.toString()).append(',')
                        }
                    }
                    sb.append("] ")
                }
            } catch (_: Exception) { }

            try {
                val cInfoMethod = node.javaClass.getMethod("getCollectionInfo")
                val cInfo = cInfoMethod.invoke(node)
                if (cInfo != null) sb.append("collectionInfo=$cInfo ")
            } catch (_: Exception) { }

            try {
                val cItemMethod = node.javaClass.getMethod("getCollectionItemInfo")
                val cItem = cItemMethod.invoke(node)
                if (cItem != null) sb.append("collectionItemInfo=$cItem ")
            } catch (_: Exception) { }

            try {
                val rInfoMethod = node.javaClass.getMethod("getRangeInfo")
                val rInfo = rInfoMethod.invoke(node)
                if (rInfo != null) sb.append("rangeInfo=$rInfo ")
            } catch (_: Exception) { }

            Log.d(TAG, sb.toString())

            for (i in 0 until node.childCount) {
                val child = node.getChild(i) ?: continue
                try {
                    traverse(child, depth + 1)
                } finally {
                    try { child.recycle() } catch (_: Exception) { }
                }
            }
        }

        traverse(root, 0)
    }
    /*
    Example of sent message from our device:
    id=com.whatsapp:id/message_text pkg=com.whatsapp text=Broscan bounds=Rect(653, 1419 - 848, 1494)
    Example of received message on our device:
    id=com.whatsapp:id/message_text pkg=com.whatsapp text=hello muie ce faci bounds=Rect(49, 1217 - 426, 1292)
    Example of contact_name:
    id=com.whatsapp:id/conversation_contact_name pkg=com.whatsapp text=+40 760 524 673 bounds=Rect(263, 149 - 631, 209)
     */

    companion object {
        private const val TAG = "QScannerService"
    }
}
