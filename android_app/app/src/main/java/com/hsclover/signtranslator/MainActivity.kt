package com.hsclover.signtranslator

import android.Manifest
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.os.Bundle
import android.util.Size
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.ImageButton
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : AppCompatActivity() {
    private val cameraExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private val httpClient = OkHttpClient.Builder()
        .pingInterval(20, TimeUnit.SECONDS)
        .build()
    private val waitingForResponse = AtomicBoolean(false)
    private var webSocket: WebSocket? = null
    private var cameraProvider: ProcessCameraProvider? = null

    private lateinit var previewView: PreviewView
    private lateinit var overlayView: KeypointOverlay
    private lateinit var serverInput: EditText
    private lateinit var portInput: EditText
    private lateinit var connectButton: Button
    private lateinit var statusView: TextView
    private lateinit var wordsView: TextView
    private lateinit var sentenceView: TextView

    private val cameraPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) startCamera() else setStatus("카메라 권한이 필요합니다")
    }

    private fun parseHandLandmarks(points: org.json.JSONArray?): List<FloatArray> {
        if (points == null) return emptyList()
        return (0 until points.length()).mapNotNull { index ->
            val point = points.optJSONArray(index) ?: return@mapNotNull null
            if (point.length() < 2) null else floatArrayOf(
                point.optDouble(0).toFloat(),
                point.optDouble(1).toFloat(),
                1f
            )
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.statusBarColor = Color.rgb(15, 23, 42)
        window.navigationBarColor = Color.rgb(15, 23, 42)
        createLayout()

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        ) {
            startCamera()
        } else {
            cameraPermission.launch(Manifest.permission.CAMERA)
        }
    }

    private fun createLayout() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(12), dp(16), dp(12))
            setBackgroundColor(Color.rgb(15, 23, 42))
        }
        setContentView(root)

        val headerRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        statusView = TextView(this).apply {
            text = "연결 대기 중"
            setTextColor(Color.WHITE)
            textSize = 14f
            setPadding(0, dp(4), dp(8), dp(8))
        }
        headerRow.addView(
            statusView,
            LinearLayout.LayoutParams(0, dp(48), 1f)
        )
        val settingsButton = ImageButton(this).apply {
            setImageResource(android.R.drawable.ic_menu_preferences)
            imageTintList = ColorStateList.valueOf(Color.WHITE)
            contentDescription = "설정"
            setBackgroundColor(Color.TRANSPARENT)
            setOnClickListener { showSettingsDialog() }
        }
        headerRow.addView(
            settingsButton,
            LinearLayout.LayoutParams(dp(48), dp(48))
        )
        root.addView(headerRow)

        val cameraContainer = FrameLayout(this).apply {
            setBackgroundColor(Color.BLACK)
        }
        previewView = PreviewView(this).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        }
        cameraContainer.addView(
            previewView,
            FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT
            )
        )
        overlayView = KeypointOverlay(this).apply {
            visibility = if (
                getSharedPreferences(PREFERENCES, MODE_PRIVATE)
                    .getBoolean(KEYPOINT_VIEW_KEY, true)
            ) View.VISIBLE else View.GONE
        }
        cameraContainer.addView(
            overlayView,
            FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT
            )
        )
        root.addView(
            cameraContainer,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                0,
                1f
            )
        )

        val results = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(12), dp(16), dp(12))
            setBackgroundColor(Color.rgb(30, 41, 59))
        }
        results.addView(label("인식된 수어 단어 (GLOSSES)"))
        wordsView = TextView(this).apply {
            text = "대기 중..."
            textSize = 20f
            setTextColor(Color.rgb(56, 189, 248))
        }
        results.addView(wordsView)
        results.addView(label("번역된 문장 (REFINED SENTENCE)"))
        sentenceView = TextView(this).apply {
            text = "PC 서버 연결 후 수어 동작을 시작하세요."
            textSize = 20f
            setTextColor(Color.rgb(74, 222, 128))
        }
        results.addView(sentenceView)
        val resultsParams = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        )
        resultsParams.topMargin = dp(12)
        root.addView(results, resultsParams)
    }

    private fun showSettingsDialog() {
        val preferences = getSharedPreferences(PREFERENCES, MODE_PRIVATE)
        serverInput = EditText(this).apply {
            hint = "PC 서버 IP 또는 호스트명"
            setSingleLine(true)
            isEnabled = webSocket == null
            inputType = android.text.InputType.TYPE_CLASS_TEXT or
                android.text.InputType.TYPE_TEXT_VARIATION_URI
            setText(preferences.getString(SERVER_IP_KEY, DEFAULT_SERVER_IP))
        }
        portInput = EditText(this).apply {
            hint = "포트"
            setSingleLine(true)
            isEnabled = webSocket == null
            inputType = android.text.InputType.TYPE_CLASS_NUMBER
            setText(preferences.getString(SERVER_PORT_KEY, DEFAULT_SERVER_PORT))
        }
        connectButton = Button(this).apply {
            text = if (webSocket == null) "서버 연결" else "연결 해제"
        }
        val keypointViewCheckBox = CheckBox(this).apply {
            text = "관절 보기"
            isChecked = preferences.getBoolean(KEYPOINT_VIEW_KEY, true)
            setOnCheckedChangeListener { _, checked ->
                preferences.edit().putBoolean(KEYPOINT_VIEW_KEY, checked).apply()
                overlayView.visibility = if (checked) View.VISIBLE else View.GONE
            }
        }

        val dialogContent = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(24), dp(8), dp(24), dp(8))
            addView(keypointViewCheckBox)
            addView(label("카메라 미리보기 위에 몸과 손가락 관절을 표시합니다."))
            addView(label("서버 IP"))
            addView(serverInput)
            addView(label("포트"))
            addView(portInput)
            addView(connectButton)
        }
        val dialog = AlertDialog.Builder(this)
            .setTitle("서버 설정")
            .setView(dialogContent)
            .setNegativeButton("닫기", null)
            .create()
        dialog.setOnShowListener {
            connectButton.setOnClickListener {
                if (webSocket == null) connectToServer() else disconnectFromServer()
                connectButton.text =
                    if (webSocket == null) "서버 연결" else "연결 해제"
            }
        }
        dialog.show()
    }

    private fun label(text: String) = TextView(this).apply {
        this.text = text
        textSize = 12f
        setTextColor(Color.LTGRAY)
        setPadding(0, dp(8), 0, dp(2))
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val provider = providerFuture.get()
            cameraProvider = provider
            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(previewView.surfaceProvider)
            }
            val analysis = ImageAnalysis.Builder()
                .setTargetResolution(Size(640, 480))
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
            analysis.setAnalyzer(cameraExecutor) { image ->
                analyzeFrame(image)
            }
            try {
                provider.unbindAll()
                provider.bindToLifecycle(
                    this,
                    CameraSelector.DEFAULT_FRONT_CAMERA,
                    preview,
                    analysis
                )
            } catch (error: Exception) {
                setStatus("카메라를 시작할 수 없습니다: ${error.localizedMessage}")
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun connectToServer() {
        val host = serverInput.text.toString().trim()
        val port = portInput.text.toString().trim().toIntOrNull()
        if (host.isBlank() || host.contains("/") || host.contains(":")) {
            setStatus("서버 IP 또는 호스트명을 확인하세요")
            return
        }
        if (port == null || port !in 1..65535) {
            setStatus("포트는 1~65535 사이의 숫자를 입력하세요")
            return
        }
        val request = try {
            Request.Builder().url("ws://$host:$port/ws").build()
        } catch (error: IllegalArgumentException) {
            setStatus("서버 주소를 확인하세요: ${error.localizedMessage}")
            return
        }
        serverInput.isEnabled = false
        portInput.isEnabled = false
        getSharedPreferences(PREFERENCES, MODE_PRIVATE).edit()
            .putString(SERVER_IP_KEY, host)
            .putString(SERVER_PORT_KEY, port.toString())
            .apply()
        setStatus("연결 시도 중 ($host:$port)...")
        webSocket = httpClient.newWebSocket(request, object : WebSocketListener() {
            override fun onOpen(socket: WebSocket, response: Response) {
                runOnUiThread {
                    connectButton.text = "연결 해제"
                    setStatus("PC 서버 연결됨 (실시간 분석 중)")
                }
            }

            override fun onMessage(socket: WebSocket, text: String) {
                waitingForResponse.set(false)
                try {
                    val json = JSONObject(text)
                    val points = json.optJSONArray("keypoints")
                    val parsedPoints = if (points == null) emptyList() else {
                        (0 until points.length()).mapNotNull { index ->
                            val point = points.optJSONArray(index) ?: return@mapNotNull null
                            if (point.length() < 3) null else floatArrayOf(
                                point.optDouble(0).toFloat(),
                                point.optDouble(1).toFloat(),
                                point.optDouble(2).toFloat()
                            )
                        }
                    }
                    val hands = json.optJSONObject("hands")
                    val parsedHands = listOf(
                        parseHandLandmarks(hands?.optJSONArray("left")),
                        parseHandLandmarks(hands?.optJSONArray("right"))
                    )
                    runOnUiThread {
                        overlayView.setKeypoints(parsedPoints)
                        overlayView.setHands(parsedHands)
                        wordsView.text = json.optString("words").ifBlank { "대기 중..." }
                        sentenceView.text = json.optString("sentence")
                            .ifBlank { "수어 동작을 시작하면 문장이 생성됩니다." }
                    }
                } catch (error: Exception) {
                    runOnUiThread { setStatus("서버 응답을 읽을 수 없습니다") }
                }
            }

            override fun onFailure(socket: WebSocket, error: Throwable, response: Response?) {
                waitingForResponse.set(false)
                webSocket = null
                runOnUiThread {
                    serverInput.isEnabled = true
                    portInput.isEnabled = true
                    connectButton.text = "서버 연결"
                    setStatus("연결 실패: ${error.localizedMessage ?: "서버 오류"}")
                }
            }

            override fun onClosed(socket: WebSocket, code: Int, reason: String) {
                waitingForResponse.set(false)
                webSocket = null
                runOnUiThread {
                    serverInput.isEnabled = true
                    portInput.isEnabled = true
                    connectButton.text = "서버 연결"
                    setStatus("서버 연결 닫힘")
                }
            }
        })
    }

    private fun disconnectFromServer() {
        webSocket?.close(1000, "User disconnected")
        webSocket = null
        waitingForResponse.set(false)
        if (::serverInput.isInitialized) serverInput.isEnabled = true
        if (::portInput.isInitialized) portInput.isEnabled = true
        if (::connectButton.isInitialized) connectButton.text = "서버 연결"
        overlayView.setKeypoints(emptyList())
        overlayView.setHands(emptyList())
        setStatus("연결 끊김")
    }

    private fun analyzeFrame(image: ImageProxy) {
        try {
            val socket = webSocket
            if (socket == null || !waitingForResponse.compareAndSet(false, true)) return

            val bitmap = image.toBitmap()
            val transformed = transformFrame(bitmap, image.imageInfo.rotationDegrees)
            val scaled = Bitmap.createScaledBitmap(transformed, 480, 640, true)
            val output = ByteArrayOutputStream()
            scaled.compress(Bitmap.CompressFormat.JPEG, 65, output)
            val sent = socket.send(ByteString.of(*output.toByteArray()))
            if (!sent) waitingForResponse.set(false)

            if (scaled !== transformed) scaled.recycle()
            if (transformed !== bitmap) transformed.recycle()
            bitmap.recycle()
        } catch (error: Exception) {
            waitingForResponse.set(false)
            setStatus("카메라 프레임 처리 오류: ${error.localizedMessage ?: "알 수 없는 오류"}")
        } finally {
            image.close()
        }
    }

    private fun transformFrame(bitmap: Bitmap, rotation: Int): Bitmap {
        val matrix = Matrix().apply {
            postRotate(rotation.toFloat())
            postScale(-1f, 1f)
        }
        return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
    }

    private fun ImageProxy.toBitmap(): Bitmap {
        val plane = planes[0]
        val buffer = plane.buffer
        buffer.rewind()
        val rowStride = plane.rowStride
        val pixelStride = plane.pixelStride
        val row = ByteArray(rowStride)
        val packed = ByteArray(width * height * 4)
        val rowBytes = width * pixelStride
        var target = 0
        for (y in 0 until height) {
            buffer.position(y * rowStride)
            buffer.get(row, 0, rowBytes)
            var xOffset = 0
            for (x in 0 until width) {
                packed[target++] = row[xOffset]
                packed[target++] = row[xOffset + 1]
                packed[target++] = row[xOffset + 2]
                packed[target++] = row[xOffset + 3]
                xOffset += pixelStride
            }
        }
        return Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).also {
            it.copyPixelsFromBuffer(ByteBuffer.wrap(packed))
        }
    }

    private fun setStatus(text: String) {
        runOnUiThread { statusView.text = text }
    }

    private fun dp(value: Int): Int =
        (value * resources.displayMetrics.density).toInt()

    override fun onDestroy() {
        cameraProvider?.unbindAll()
        disconnectFromServer()
        cameraExecutor.shutdown()
        httpClient.dispatcher.executorService.shutdown()
        super.onDestroy()
    }

    private class KeypointOverlay(context: android.content.Context) : View(context) {
        private val edges = arrayOf(
            5 to 6, 5 to 7, 7 to 9, 6 to 8, 8 to 10, 5 to 11, 6 to 12, 11 to 12
        )
        private val handEdges = arrayOf(
            0 to 1, 1 to 2, 2 to 3, 3 to 4, 0 to 5, 5 to 6, 6 to 7, 7 to 8,
            5 to 9, 9 to 10, 10 to 11, 11 to 12, 9 to 13, 13 to 14, 14 to 15,
            15 to 16, 13 to 17, 17 to 18, 18 to 19, 19 to 20, 0 to 17
        )
        private val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.CYAN
            strokeWidth = 3f
            style = Paint.Style.STROKE
        }
        private val pointPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
        }
        private var keypoints: List<FloatArray> = emptyList()
        private var hands: List<List<FloatArray>> = emptyList()

        fun setKeypoints(points: List<FloatArray>) {
            keypoints = points
            invalidate()
        }

        fun setHands(points: List<List<FloatArray>>) {
            hands = points
            invalidate()
        }

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            val scale = previewScale()
            val offsetX = (width - scale * SOURCE_WIDTH) / 2f
            val offsetY = (height - scale * SOURCE_HEIGHT) / 2f

            if (keypoints.size >= 17) {
                for ((first, second) in edges) {
                    val a = keypoints[first]
                    val b = keypoints[second]
                    if (a[2] > 0.45f && b[2] > 0.45f) {
                        canvas.drawLine(
                            offsetX + a[0] * SOURCE_WIDTH * scale,
                            offsetY + a[1] * SOURCE_HEIGHT * scale,
                            offsetX + b[0] * SOURCE_WIDTH * scale,
                            offsetY + b[1] * SOURCE_HEIGHT * scale,
                            linePaint
                        )
                    }
                }
                keypoints.forEachIndexed { index, point ->
                    if (point[2] > 0.45f) {
                        pointPaint.color = if (index == 9 || index == 10) {
                            Color.rgb(244, 63, 94)
                        } else {
                            Color.rgb(74, 222, 128)
                        }
                        canvas.drawCircle(
                            offsetX + point[0] * SOURCE_WIDTH * scale,
                            offsetY + point[1] * SOURCE_HEIGHT * scale,
                            if (index == 9 || index == 10) 7f else 5f,
                            pointPaint
                        )
                    }
                }
            }

            hands.forEachIndexed { handIndex, hand ->
                if (hand.size != 21) return@forEachIndexed
                val color = if (handIndex == 0) Color.rgb(251, 146, 60) else Color.rgb(192, 132, 252)
                linePaint.color = color
                pointPaint.color = color
                for ((first, second) in handEdges) {
                    val a = hand[first]
                    val b = hand[second]
                    canvas.drawLine(
                        offsetX + a[0] * SOURCE_WIDTH * scale,
                        offsetY + a[1] * SOURCE_HEIGHT * scale,
                        offsetX + b[0] * SOURCE_WIDTH * scale,
                        offsetY + b[1] * SOURCE_HEIGHT * scale,
                        linePaint
                    )
                }
                hand.forEach { point ->
                    canvas.drawCircle(
                        offsetX + point[0] * SOURCE_WIDTH * scale,
                        offsetY + point[1] * SOURCE_HEIGHT * scale,
                        3.5f,
                        pointPaint
                    )
                }
            }
            linePaint.color = Color.CYAN
        }

        private fun previewScale(): Float = maxOf(
            width / SOURCE_WIDTH,
            height / SOURCE_HEIGHT
        )

        companion object {
            private const val SOURCE_WIDTH = 480f
            private const val SOURCE_HEIGHT = 640f
        }
    }

    companion object {
        private const val PREFERENCES = "sign_translator"
        private const val SERVER_IP_KEY = "server_ip"
        private const val SERVER_PORT_KEY = "server_port"
        private const val KEYPOINT_VIEW_KEY = "keypoint_view"
        private const val DEFAULT_SERVER_IP = "192.168.0.10"
        private const val DEFAULT_SERVER_PORT = "8000"
    }
}
