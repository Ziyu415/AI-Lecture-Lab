extends LabBase
## Lab 2.1: Convolutional Neural Network (CNN) — Receptive Field, Sliding 3x3 Kernel,
## ReLU Non-Linearity & 2x2 Max Pooling.
## Supports live pixel painting on the 10x10 input grid, clickable 3x3 kernel editing,
## animated sliding window with glowing projection rays, and exact 9-term MAC breakdown.

const IN_N := 10
const K_N := 3

var _canvas: Control
var _img_opt: OptionButton
var _kernel_opt: OptionButton
var _stride_opt: OptionButton
var _chk_pad: CheckButton
var _chk_relu: CheckButton
var _chk_pool: CheckButton
var _scan_btn: Button
var _mac_rtl: RichTextLabel

var _img_preset: int = 0
var _kernel_preset: int = 0
var _stride: int = 1
var _padding: int = 0
var _use_relu: bool = true
var _use_pool: bool = false

# 2D grids stored flat (row-major)
var _input_grid: PackedFloat32Array = PackedFloat32Array()
var _kernel: PackedFloat32Array = PackedFloat32Array()
var _out_n: int = 8
var _out_grid: PackedFloat32Array = PackedFloat32Array()
var _pool_n: int = 4
var _pool_grid: PackedFloat32Array = PackedFloat32Array()
var _pool_argmax: PackedInt32Array = PackedInt32Array()

# Sliding cursor in output coordinates
var _cur_r: int = 3
var _cur_c: int = 3
var _scanning: bool = false
var _scan_accum: float = 0.0

# Interactive layout rects cached during _draw
var _rect_in := Rect2()
var _rect_k := Rect2()
var _rect_out := Rect2()
var _rect_pool := Rect2()
var _painting: bool = false
var _paint_val: float = 1.0


func get_lab_id() -> String:
	return "lab_06"


func get_lab_title() -> String:
	return "2.1 卷积神经网络 CNN"


func _ready() -> void:
	_input_grid.resize(IN_N * IN_N)
	_kernel.resize(K_N * K_N)
	_build_ui()
	_load_image_preset(0)
	_load_kernel_preset(4)  # Start on Nodule + Blob/LoG detector!
	_kernel_opt.select(4)


func _build_ui() -> void:
	var hbox := HBoxContainer.new()
	hbox.set_anchors_preset(Control.PRESET_FULL_RECT)
	hbox.add_theme_constant_override("separation", 10)
	add_child(hbox)

	# --- Left: Interactive 3-Stage CNN Visualization Canvas ---
	var stage_panel := PanelContainer.new()
	stage_panel.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	stage_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	stage_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.048, 0.066, 0.112, 0.92), Palette.PANEL_BORDER, 10, 1
	))
	hbox.add_child(stage_panel)

	var wrap := Control.new()
	wrap.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	wrap.size_flags_vertical = Control.SIZE_EXPAND_FILL
	stage_panel.add_child(wrap)

	_canvas = Control.new()
	_canvas.set_anchors_preset(Control.PRESET_FULL_RECT)
	_canvas.clip_contents = true
	_canvas.mouse_filter = Control.MOUSE_FILTER_STOP
	_canvas.draw.connect(_on_canvas_draw)
	_canvas.gui_input.connect(_on_canvas_input)
	wrap.add_child(_canvas)

	var c_help := HelpBadge.new(
		"画布直接交互说明",
		"左侧涂抹画图 · 中间点击改卷积核权重 · 右侧悬停/点击任意输出格定位感受野。",
		"[b][color=#38BDF8]三区联动交互[/color][/b]\n• [b]左 · 输入图像[/b]：左键拖动涂亮像素，右键拖动擦除像素，实时重算整张特征图。\n• [b]中 · 3×3 卷积核[/b]：点击任意权重格可循环切换权重值（-1 / 0 / +1 / +2），亲手设计滤镜！\n• [b]右 · 输出特征图[/b]：移动鼠标悬停或点击任意输出格，金色 3×3 窗口立即跳到对应的感受野，并在右侧列出精确的 9 项乘加明细。"
	)
	c_help.anchor_left = 1.0
	c_help.anchor_right = 1.0
	c_help.offset_left = -28
	c_help.offset_right = -6
	c_help.offset_top = 6
	c_help.offset_bottom = 28
	wrap.add_child(c_help)

	# --- Right Sidebar: Compact 280px ---
	var side_panel := PanelContainer.new()
	side_panel.custom_minimum_size = Vector2(280, 0)
	side_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	hbox.add_child(side_panel)
	sidebar_panel = side_panel

	var scroll := ScrollContainer.new()
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	scroll.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	scroll.size_flags_vertical = Control.SIZE_EXPAND_FILL
	side_panel.add_child(scroll)

	var svb := VBoxContainer.new()
	svb.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	svb.add_theme_constant_override("separation", 7)
	scroll.add_child(svb)

	svb.add_child(Palette.make_section_header(
		"输入图像", Palette.CYAN,
		"二维图像像素矩阵",
		"灰度图本质是二维数值矩阵（0=黑，1=亮），可直接在左图手绘修改。",
		"在医学影像（CT / MRI / 病理切片）中，每个像素或体素都是代表组织密度或灰度的数值。CNN 直接在这个二维网格上滑动滤镜提取病灶与边缘特征。"
	))

	_img_opt = Palette.make_option_button()
	_img_opt.add_item("① 模拟医学结节切片", 0)
	_img_opt.add_item("② 十字与斜边几何", 1)
	_img_opt.add_item("③ 手写数字 7", 2)
	_img_opt.select(0)
	_img_opt.item_selected.connect(_load_image_preset)
	svb.add_child(_img_opt)

	svb.add_child(Palette.make_section_header(
		"3×3 卷积核 K", Palette.GOLD,
		"卷积核与权重共享",
		"同一组 3×3 权重扫过整张图：参数量极少，且具备平移等变性。",
		"[b][color=#FBBF24]常用经典滤镜直觉[/color][/b]\n• [b]垂直/水平边缘 Sobel[/b]：左右或上下亮度差越大，输出响应越强。\n• [b]斑点/结节检测 LoG[/b]：中心正权重、四周负权重——专门点亮四周暗中间亮的孤立圆形结节！\n• [b]锐化 / 平滑模糊[/b]：分别增强高频细节或平均降噪。\n\n在真实深度 CNN 中，这些 3×3 数字不是人工写的，而是由反向传播自动学出来的！"
	))

	_kernel_opt = Palette.make_option_button()
	_kernel_opt.add_item("垂直边缘 Sobel-X", 0)
	_kernel_opt.add_item("水平边缘 Sobel-Y", 1)
	_kernel_opt.add_item("高频锐化 Sharpen", 2)
	_kernel_opt.add_item("均值平滑 Blur", 3)
	_kernel_opt.add_item("结节斑点检测 LoG", 4)
	_kernel_opt.item_selected.connect(_load_kernel_preset)
	svb.add_child(_kernel_opt)

	var st_row := HBoxContainer.new()
	st_row.add_theme_constant_override("separation", 6)
	svb.add_child(st_row)
	var stl := Label.new()
	stl.text = "步幅 Stride"
	stl.add_theme_font_size_override("font_size", 13)
	st_row.add_child(stl)
	st_row.add_child(HelpBadge.new(
		"步幅 s 与填充 p",
		"输出尺寸公式：H_out = floor((H + 2p - k) / s) + 1。",
		"• [b]Stride s[/b]：卷积核每次移动几格；s=2 会把特征图宽高直接减半。\n• [b]Padding p[/b]：在输入图像外围补一圈 0，使 3×3 卷积（s=1, p=1）输出保持与原图同样尺寸，且不丢失边缘信息。"
	))
	_stride_opt = Palette.make_option_button()
	_stride_opt.add_item("s = 1", 1)
	_stride_opt.add_item("s = 2", 2)
	_stride_opt.select(0)
	_stride_opt.item_selected.connect(func(idx: int) -> void:
		_stride = 1 if idx == 0 else 2
		_recompute_feature_maps()
		pulse_symbol("stride", 0.7)
	)
	st_row.add_child(_stride_opt)

	var t_pad := Palette.make_toggle_with_help(
		"边缘零填充 Padding", false,
		"Zero Padding 零填充",
		"在输入外圈补 1 圈 0（p=1），让边缘像素也能居于卷积核中心。",
		"不填充时，10×10 经 3×3 卷积会缩小为 8×8；开启 p=1 后输出保持 10×10，适合深层网络堆叠。"
	)
	_chk_pad = t_pad["check"]
	_chk_pad.toggled.connect(func(v: bool) -> void:
		_padding = 1 if v else 0
		_recompute_feature_maps()
	)
	svb.add_child(t_pad["row"])

	var t_relu := Palette.make_toggle_with_help(
		"ReLU 激活", true,
		"特征图上的 ReLU",
		"将卷积结果中的负数全部截断为 0，只保留正向匹配的特征响应。",
		"负值往往代表反方向边缘或背景抑制；经过 ReLU(z) = max(0, z) 后，特征图变得稀疏清晰，高亮区域即为目标特征所在位置。"
	)
	_chk_relu = t_relu["check"]
	_chk_relu.toggled.connect(func(v: bool) -> void:
		_use_relu = v
		_recompute_feature_maps()
		pulse_symbol("sigma", 0.7)
	)
	svb.add_child(t_relu["row"])

	var t_pool := Palette.make_toggle_with_help(
		"2×2 最大池化", false,
		"Max Pooling 最大池化",
		"每 2×2 区域只保留最大响应值，既减半尺寸又获得局部平移不变性。",
		"即使图像里的结节或边缘轻微偏移 1 个像素，2×2 区域内的最大值依然不变——这让深层网络视野（感受野）迅速扩大，并对微小抖动更鲁棒。"
	)
	_chk_pool = t_pool["check"]
	_chk_pool.toggled.connect(func(v: bool) -> void:
		_use_pool = v
		_recompute_feature_maps()
	)
	svb.add_child(t_pool["row"])

	var btn_row := HBoxContainer.new()
	btn_row.add_theme_constant_override("separation", 6)
	svb.add_child(btn_row)

	_scan_btn = Button.new()
	_scan_btn.text = "▶ 自动扫描"
	_scan_btn.toggle_mode = true
	_scan_btn.focus_mode = Control.FOCUS_NONE
	_scan_btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_scan_btn.toggled.connect(func(v: bool) -> void:
		_scanning = v
		_scan_btn.text = "⏸ 暂停扫描" if v else "▶ 自动扫描"
	)
	btn_row.add_child(_scan_btn)

	var step_btn := Button.new()
	step_btn.text = "下一窗"
	step_btn.focus_mode = Control.FOCUS_NONE
	step_btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	step_btn.pressed.connect(step_forward)
	btn_row.add_child(step_btn)

	svb.add_child(HSeparator.new())
	svb.add_child(Palette.make_section_label("当前窗口逐元素乘加", Palette.VIOLET))

	_mac_rtl = RichTextLabel.new()
	_mac_rtl.bbcode_enabled = true
	_mac_rtl.fit_content = true
	_mac_rtl.scroll_active = false
	_mac_rtl.add_theme_font_override("normal_font", Palette.font_math)
	_mac_rtl.add_theme_font_size_override("normal_font_size", 12)
	svb.add_child(_mac_rtl)


func _load_image_preset(idx: int) -> void:
	_img_preset = idx
	for i in range(IN_N * IN_N):
		_input_grid[i] = 0.0

	if idx == 0:
		# Simulated medical CT/pathology slice: bright focal nodule + subtle vessel rib edge
		for r in range(IN_N):
			for c in range(IN_N):
				var v := 0.10
				# Outer curved organ boundary on left
				if c <= 1:
					v = 0.45
				# Bright focal round nodule around (4.5, 5.5)
				var d := Vector2(c - 5.5, r - 4.5).length()
				if d < 1.8:
					v = maxf(v, clampf(1.0 - d * 0.35, 0.2, 1.0))
				# Secondary faint vessel line
				if r == 8 and c >= 2 and c <= 8:
					v = maxf(v, 0.65)
				_input_grid[r * IN_N + c] = v
	elif idx == 1:
		# Cross + diagonal bar
		for r in range(IN_N):
			for c in range(IN_N):
				var v := 0.0
				if c == 3 or r == 5:
					v = 0.95
				if r == c and r >= 1 and r <= 8:
					v = 0.85
				_input_grid[r * IN_N + c] = v
	else:
		# Digit 7
		var rows := [
			"..........",
			"..111111..",
			"..111111..",
			"......11..",
			".....11...",
			"....11....",
			"...11.....",
			"...11.....",
			"..11......",
			".........."
		]
		for r in range(IN_N):
			var line: String = rows[r]
			for c in range(IN_N):
				_input_grid[r * IN_N + c] = 0.95 if line[c] == "1" else 0.05

	_recompute_feature_maps()


func _load_kernel_preset(idx: int) -> void:
	_kernel_preset = idx
	var presets := [
		[-1.0, 0.0, 1.0,  -2.0, 0.0, 2.0,  -1.0, 0.0, 1.0],      # Sobel X
		[-1.0, -2.0, -1.0,  0.0, 0.0, 0.0,  1.0, 2.0, 1.0],      # Sobel Y
		[0.0, -1.0, 0.0,  -1.0, 5.0, -1.0,  0.0, -1.0, 0.0],     # Sharpen
		[0.11, 0.11, 0.11,  0.11, 0.12, 0.11,  0.11, 0.11, 0.11],# Blur
		[-0.5, -1.0, -0.5,  -1.0, 6.0, -1.0,  -0.5, -1.0, -0.5]  # Blob / Nodule LoG
	]
	var arr: Array = presets[clampi(idx, 0, presets.size() - 1)]
	for i in range(9):
		_kernel[i] = float(arr[i])
	_recompute_feature_maps()
	pulse_symbol("K", 0.8)


func _sample_in(r: int, c: int) -> float:
	if r < 0 or r >= IN_N or c < 0 or c >= IN_N:
		return 0.0
	return float(_input_grid[r * IN_N + c])


func _recompute_feature_maps() -> void:
	_out_n = int(floor(float(IN_N + 2 * _padding - K_N) / float(_stride))) + 1
	_out_grid.resize(_out_n * _out_n)
	for orow in range(_out_n):
		for ocol in range(_out_n):
			var s := 0.0
			for u in range(K_N):
				for v in range(K_N):
					var ir := orow * _stride + u - _padding
					var ic := ocol * _stride + v - _padding
					s += _sample_in(ir, ic) * float(_kernel[u * K_N + v])
			_out_grid[orow * _out_n + ocol] = maxf(0.0, s) if _use_relu else s

	_pool_n = maxi(1, _out_n / 2)
	_pool_grid.resize(_pool_n * _pool_n)
	_pool_argmax.resize(_pool_n * _pool_n)
	for pr in range(_pool_n):
		for pc in range(_pool_n):
			var best := -1e9
			var best_idx := 0
			for dr in range(2):
				for dc in range(2):
					var rr := mini(pr * 2 + dr, _out_n - 1)
					var cc := mini(pc * 2 + dc, _out_n - 1)
					var val := float(_out_grid[rr * _out_n + cc])
					if val > best:
						best = val
						best_idx = rr * _out_n + cc
			_pool_grid[pr * _pool_n + pc] = best
			_pool_argmax[pr * _pool_n + pc] = best_idx

	_cur_r = clampi(_cur_r, 0, _out_n - 1)
	_cur_c = clampi(_cur_c, 0, _out_n - 1)
	_update_mac_and_formula()
	_canvas.queue_redraw()


func step_forward() -> void:
	_cur_c += 1
	if _cur_c >= _out_n:
		_cur_c = 0
		_cur_r = (_cur_r + 1) % _out_n
	pulse_symbol("Y", 0.5)
	_update_mac_and_formula()
	_canvas.queue_redraw()


func reset_lab() -> void:
	_scanning = false
	if _scan_btn != null:
		_scan_btn.set_pressed_no_signal(false)
		_scan_btn.text = "▶ 自动扫描"
	_load_image_preset(_img_preset)
	_load_kernel_preset(_kernel_preset)
	_cur_r = mini(3, _out_n - 1)
	_cur_c = mini(3, _out_n - 1)
	_update_mac_and_formula()
	_canvas.queue_redraw()


func _process(delta: float) -> void:
	if not _scanning:
		return
	_scan_accum += delta
	if _scan_accum >= 0.18:
		_scan_accum = 0.0
		step_forward()


func _update_mac_and_formula() -> void:
	var raw_sum := 0.0
	var terms: Array[String] = []
	for u in range(K_N):
		for v in range(K_N):
			var ir := _cur_r * _stride + u - _padding
			var ic := _cur_c * _stride + v - _padding
			var xv := _sample_in(ir, ic)
			var kv := float(_kernel[u * K_N + v])
			var prod := xv * kv
			raw_sum += prod
			if absf(kv) > 0.001 and absf(xv) > 0.001:
				terms.append("%.1f×%+.1f" % [xv, kv])
	var y_val := maxf(0.0, raw_sum) if _use_relu else raw_sum
	var expr := " + ".join(terms.slice(0, 4))
	if terms.size() > 4:
		expr += " + …"
	if expr.is_empty():
		expr = "0"

	_mac_rtl.text = (
		"[color=%s]窗口位置 (i=%d, j=%d)[/color]\n" +
		"原始点积 Σ X·K = [color=%s]%+.2f[/color]\n" +
		"输出 Y[i,j] = [b][color=%s]%+.2f[/color][/b]\n" +
		"[color=%s]尺寸：%d×%d → %d×%d%s[/color]"
	) % [
		Palette.HEX_GOLD, _cur_r, _cur_c,
		Palette.HEX_CYAN, raw_sum,
		Palette.HEX_EMERALD if y_val > 0.0 else Palette.HEX_MUTED, y_val,
		Palette.HEX_TEXT, IN_N, IN_N, _out_n, _out_n,
		(" → Pool %d×%d" % [_pool_n, _pool_n]) if _use_pool else ""
	]

	emit_formula(
		"二维离散卷积 · 2D Convolution",
		[
			{"key": "Y", "text": "Y[i,j]", "color": Palette.HEX_EMERALD},
			{"key": "", "text": " = ", "color": Palette.HEX_TEXT},
			{"key": "sigma", "text": "σ" if _use_relu else "", "color": Palette.HEX_VIOLET},
			{"key": "", "text": "(" if _use_relu else "", "color": Palette.HEX_TEXT},
			{"key": "", "text": "Σ_u Σ_v X[", "color": Palette.HEX_TEXT},
			{"key": "stride", "text": "s", "color": Palette.HEX_GOLD},
			{"key": "", "text": "·i+u, ", "color": Palette.HEX_TEXT},
			{"key": "stride", "text": "s", "color": Palette.HEX_GOLD},
			{"key": "", "text": "·j+v] · ", "color": Palette.HEX_TEXT},
			{"key": "K", "text": "K[u,v]", "color": Palette.HEX_CYAN},
			{"key": "", "text": ")" if _use_relu else "", "color": Palette.HEX_TEXT}
		],
		"[color=%s](i,j)=(%d,%d)[/color]  [color=%s]s=%d p=%d[/color]  [color=%s]ΣX·K=%+.2f[/color]  [color=%s]Y=%+.2f[/color]" % [
			Palette.HEX_GOLD, _cur_r, _cur_c, Palette.HEX_TEXT, _stride, _padding,
			Palette.HEX_CYAN, raw_sum, Palette.HEX_EMERALD, y_val
		],
		"同一个 3×3 卷积核扫遍全图，每个输出像素只汇总其局部感受野内的特征。",
		"用共享的 3×3 权重矩阵 K 与输入局部窗口逐元素相乘再求和，生成特征响应图 Y。",
		"[b][color=#38BDF8]一、逐符号拆解[/color][/b]\n• [b]X[s·i+u, s·j+v][/b]：输入图像在当前金色 3×3 感受野内的像素灰度值。\n• [color=#38BDF8][b]K[u, v][/b][/color]：3×3 卷积核权重（全图共享，仅有 9 个可学习参数！）。\n• [color=#FBBF24][b]s[/b][/color]（Stride 步幅）：窗口每次滑动的格数。\n• [color=#A78BFA][b]σ[/b][/color]（激活函数，如 ReLU）：滤除负响应，只保留显著特征。\n• [color=#34D399][b]Y[i, j][/b][/color]：输出特征图在第 (i, j) 格的激活强度。\n\n[b][color=#34D399]二、核心直觉[/color][/b]\n卷积运算本质上是「模板匹配」：输入窗口的亮暗图案越像卷积核 K，点积响应 Y[i,j] 就越亮！"
	)


func _on_canvas_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var mb: InputEventMouseButton = event
		if mb.button_index == MOUSE_BUTTON_LEFT or mb.button_index == MOUSE_BUTTON_RIGHT:
			if mb.pressed:
				if _rect_in.has_point(mb.position):
					_painting = true
					_paint_val = 1.0 if mb.button_index == MOUSE_BUTTON_LEFT else 0.0
					_paint_at(mb.position)
				elif _rect_k.has_point(mb.position) and mb.button_index == MOUSE_BUTTON_LEFT:
					var cell_w := _rect_k.size.x / float(K_N)
					var kc := clampi(int((mb.position.x - _rect_k.position.x) / cell_w), 0, K_N - 1)
					var kr := clampi(int((mb.position.y - _rect_k.position.y) / cell_w), 0, K_N - 1)
					var cur := float(_kernel[kr * K_N + kc])
					var next_v := 0.0 if cur < -0.5 else (1.0 if cur < 0.5 else (2.0 if cur < 1.5 else -1.0))
					_kernel[kr * K_N + kc] = next_v
					_recompute_feature_maps()
					pulse_symbol("K", 0.6)
				elif _rect_out.has_point(mb.position):
					_select_out_cell(mb.position)
			else:
				_painting = false
	elif event is InputEventMouseMotion:
		var mm: InputEventMouseMotion = event
		if _painting and _rect_in.has_point(mm.position):
			_paint_at(mm.position)
		elif not _scanning and _rect_out.has_point(mm.position):
			_select_out_cell(mm.position)


func _paint_at(pos: Vector2) -> void:
	var cell := _rect_in.size.x / float(IN_N)
	var c := clampi(int((pos.x - _rect_in.position.x) / cell), 0, IN_N - 1)
	var r := clampi(int((pos.y - _rect_in.position.y) / cell), 0, IN_N - 1)
	_input_grid[r * IN_N + c] = _paint_val
	_recompute_feature_maps()


func _select_out_cell(pos: Vector2) -> void:
	var cell := _rect_out.size.x / float(_out_n)
	var c := clampi(int((pos.x - _rect_out.position.x) / cell), 0, _out_n - 1)
	var r := clampi(int((pos.y - _rect_out.position.y) / cell), 0, _out_n - 1)
	if r != _cur_r or c != _cur_c:
		_cur_r = r
		_cur_c = c
		_update_mac_and_formula()
		_canvas.queue_redraw()


func _on_canvas_draw() -> void:
	var sz := _canvas.size
	if sz.x < 120.0 or sz.y < 120.0:
		return

	var pad_x := 22.0
	var top_y := 46.0
	var avail_h := sz.y - top_y - 26.0
	var avail_w := sz.x - pad_x * 2.0

	var in_side := minf(avail_h * 0.88, avail_w * (0.35 if _use_pool else 0.40))
	var k_side := minf(in_side * 0.46, 132.0)
	var out_side := minf(avail_h * 0.88, avail_w * (0.28 if _use_pool else 0.36))
	var pool_side := minf(avail_h * 0.52, avail_w * 0.18) if _use_pool else 0.0

	var gap := (avail_w - in_side - k_side - out_side - pool_side) / (4.0 if _use_pool else 3.0)
	gap = maxf(gap, 14.0)

	var x0 := pad_x + gap * 0.35
	var y_center := top_y + avail_h * 0.5
	_rect_in = Rect2(Vector2(x0, y_center - in_side * 0.5), Vector2(in_side, in_side))
	_rect_k = Rect2(Vector2(_rect_in.end.x + gap, y_center - k_side * 0.5), Vector2(k_side, k_side))
	_rect_out = Rect2(Vector2(_rect_k.end.x + gap, y_center - out_side * 0.5), Vector2(out_side, out_side))
	_rect_pool = Rect2(Vector2(_rect_out.end.x + gap, y_center - pool_side * 0.5), Vector2(pool_side, pool_side))

	# Titles
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(_rect_in.position.x, _rect_in.position.y - 10), "① 输入矩阵 X (%d×%d)" % [IN_N, IN_N], HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.CYAN)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(_rect_k.position.x, _rect_k.position.y - 10), "② 卷积核 K (3×3)", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.GOLD)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(_rect_out.position.x, _rect_out.position.y - 10), "③ 特征图 Y (%d×%d)" % [_out_n, _out_n], HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.EMERALD)
	if _use_pool:
		Palette.draw_text(_canvas, Palette.font_bold, Vector2(_rect_pool.position.x, _rect_pool.position.y - 10), "④ 池化 (%d×%d)" % [_pool_n, _pool_n], HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.VIOLET)

	# 1. Draw Input 10x10 Grid
	var in_cell := in_side / float(IN_N)
	for r in range(IN_N):
		for c in range(IN_N):
			var v := float(_input_grid[r * IN_N + c])
			var cr := Rect2(_rect_in.position + Vector2(c * in_cell, r * in_cell), Vector2(in_cell - 1.0, in_cell - 1.0))
			var col := Color(0.06, 0.09, 0.16, 1.0).lerp(Color(0.24, 0.80, 0.98, 1.0), v)
			_canvas.draw_rect(cr, col, true)
			_canvas.draw_rect(cr, Color(0.18, 0.26, 0.40, 0.5), false, 0.8)

	# Active 3x3 receptive field box on input
	var rf_r0 := _cur_r * _stride - _padding
	var rf_c0 := _cur_c * _stride - _padding
	var rf_rect := Rect2(
		_rect_in.position + Vector2(rf_c0 * in_cell, rf_r0 * in_cell),
		Vector2(K_N * in_cell, K_N * in_cell)
	)
	_canvas.draw_rect(rf_rect, Color(Palette.GOLD.r, Palette.GOLD.g, Palette.GOLD.b, 0.16), true)
	_canvas.draw_rect(rf_rect, Palette.GOLD, false, 2.4)

	# 2. Draw 3x3 Kernel Matrix
	var k_cell := k_side / float(K_N)
	for r in range(K_N):
		for c in range(K_N):
			var kv := float(_kernel[r * K_N + c])
			var cr := Rect2(_rect_k.position + Vector2(c * k_cell, r * k_cell), Vector2(k_cell - 1.5, k_cell - 1.5))
			var col := Color(0.10, 0.13, 0.21, 1.0)
			if kv > 0.01:
				col = col.lerp(Palette.CYAN, clampf(kv / 4.0, 0.20, 0.85))
			elif kv < -0.01:
				col = col.lerp(Palette.CORAL, clampf(absf(kv) / 3.0, 0.20, 0.85))
			_canvas.draw_rect(cr, col, true)
			_canvas.draw_rect(cr, Palette.GOLD, false, 1.0)
			Palette.draw_text(_canvas, Palette.font_math, cr.position + Vector2(6.0, k_cell * 0.62), "%+.1f" % kv, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color.WHITE)

	# 3. Draw Output Feature Map
	var max_abs := 0.5
	for val in _out_grid:
		max_abs = maxf(max_abs, absf(float(val)))

	var out_cell := out_side / float(_out_n)
	for r in range(_out_n):
		for c in range(_out_n):
			var val := float(_out_grid[r * _out_n + c])
			var cr := Rect2(_rect_out.position + Vector2(c * out_cell, r * out_cell), Vector2(out_cell - 1.0, out_cell - 1.0))
			var col := Color(0.06, 0.09, 0.16, 1.0)
			if val > 0.001:
				col = col.lerp(Palette.EMERALD, clampf(val / max_abs, 0.0, 1.0))
			elif val < -0.001:
				col = col.lerp(Palette.CORAL, clampf(absf(val) / max_abs, 0.0, 1.0))
			_canvas.draw_rect(cr, col, true)
			_canvas.draw_rect(cr, Color(0.18, 0.26, 0.40, 0.5), false, 0.8)

	var out_hi := Rect2(_rect_out.position + Vector2(_cur_c * out_cell, _cur_r * out_cell), Vector2(out_cell, out_cell))
	_canvas.draw_rect(out_hi, Palette.GOLD, false, 2.5)

	# Glowing projection rays: Input RF -> Kernel -> Output Cell
	var ray_col := Color(Palette.GOLD.r, Palette.GOLD.g, Palette.GOLD.b, 0.55)
	_canvas.draw_line(Vector2(rf_rect.end.x, rf_rect.position.y), _rect_k.position, ray_col, 1.5, true)
	_canvas.draw_line(rf_rect.end, Vector2(_rect_k.position.x, _rect_k.end.y), ray_col, 1.5, true)
	_canvas.draw_line(Vector2(_rect_k.end.x, _rect_k.position.y), out_hi.get_center(), ray_col, 1.5, true)
	_canvas.draw_line(_rect_k.end, out_hi.get_center(), ray_col, 1.5, true)

	# 4. Optional 2x2 Max Pooling Map
	if _use_pool:
		var p_cell := pool_side / float(_pool_n)
		for pr in range(_pool_n):
			for pc in range(_pool_n):
				var val := float(_pool_grid[pr * _pool_n + pc])
				var cr := Rect2(_rect_pool.position + Vector2(pc * p_cell, pr * p_cell), Vector2(p_cell - 1.5, p_cell - 1.5))
				var col := Color(0.06, 0.09, 0.16, 1.0).lerp(Palette.VIOLET, clampf(maxf(val, 0.0) / max_abs, 0.0, 1.0))
				_canvas.draw_rect(cr, col, true)
				_canvas.draw_rect(cr, Color(0.32, 0.42, 0.62, 0.65), false, 1.0)
		var cur_pr := mini(_cur_r / 2, _pool_n - 1)
		var cur_pc := mini(_cur_c / 2, _pool_n - 1)
		var pool_box_out := Rect2(_rect_out.position + Vector2(cur_pc * 2 * out_cell, cur_pr * 2 * out_cell), Vector2(2 * out_cell, 2 * out_cell))
		var pool_hi := Rect2(_rect_pool.position + Vector2(cur_pc * p_cell, cur_pr * p_cell), Vector2(p_cell, p_cell))
		_canvas.draw_rect(pool_box_out, Palette.VIOLET, false, 2.0)
		_canvas.draw_rect(pool_hi, Palette.VIOLET, false, 2.4)
		_canvas.draw_line(Vector2(pool_box_out.end.x, pool_box_out.get_center().y), Vector2(pool_hi.position.x, pool_hi.get_center().y), Color(Palette.VIOLET.r, Palette.VIOLET.g, Palette.VIOLET.b, 0.65), 1.6, true)
