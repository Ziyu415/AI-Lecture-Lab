extends LabBase
## Lab 3.5: Context Length Wall & Efficient Attention
## Mode 0: FlashAttention (HBM vs SRAM Tiling + exact Online Softmax)
## Mode 1: Sparse (Sliding Window + Global Anchors) vs Linear / SSM (Mamba)
## Mode 2: MHA -> GQA -> MQA -> MLA (KV Head Compression)

enum Mode { FLASH, SPARSE_SSM, KV_ARCH }

const SEQ_PRESETS: Array = [
	{"n": 512,    "tag": "512",  "med": "门诊短病历"},
	{"n": 8192,   "tag": "8K",   "med": "住院全病程"},
	{"n": 32768,  "tag": "32K",  "med": "3D CT 切片"},
	{"n": 131072, "tag": "128K", "med": "WSI 病理全片"},
]

const KV_ARCHS: Array = [
	{"name": "MHA", "kv_heads": 8, "ratio": 1.0,  "desc": "每个 Q 头独占一对 K/V"},
	{"name": "GQA", "kv_heads": 2, "ratio": 4.0,  "desc": "每 4 个 Q 头共享 1 组 K/V"},
	{"name": "MQA", "kv_heads": 1, "ratio": 8.0,  "desc": "全部 Q 头共享 1 组 K/V"},
	{"name": "MLA", "kv_heads": 0, "ratio": 16.0, "desc": "压缩为低秩潜向量 c_KV"},
]

var _mode: int = Mode.FLASH
var _seq_idx: int = 2
var _kv_idx: int = 1
var _win_radius: int = 2

# FlashAttention 4x4 tile simulation with real Online Softmax verification
var _tile_i: int = 0
var _tile_j: int = 0
var _pulse: float = 0.0
var _flash_scores: Array = []
var _flash_v: Array = []
var _running_m: float = -1e9
var _running_l: float = 0.0
var _running_o: float = 0.0
var _exact_o: float = 0.0
var _last_alpha: float = 1.0

# Sparse / SSM scan state
var _scan_t: int = 5
const N_VIS := 12

# Auto-demo
var _auto_demo := false
var _auto_timer := 0.0

# UI refs
var _canvas: Control
var _mode_opt: OptionButton
var _seq_opt: OptionButton
var _kv_opt: OptionButton
var _kv_row: Control
var _win_slider: HSlider
var _win_val_lbl: Label
var _win_box: Control
var _auto_btn: Button
var _status_lbl: Label


func get_lab_id() -> String:
	return "lab_15"


func get_lab_title() -> String:
	return "3.5 长度瓶颈与高效注意力 · FlashAttention、稀疏/SSM 与 GQA/MLA"


func _ready() -> void:
	_init_flash_data()
	_build_ui()
	_recompute_flash_step()
	_update_formula()
	_update_status()


func _init_flash_data() -> void:
	_flash_scores = [
		[1.45, 0.30, -0.40, 0.85],
		[0.20, 1.80, 0.65, -0.35],
		[-0.50, 0.40, 1.60, 0.90],
		[0.75, -0.20, 0.55, 1.95],
	]
	_flash_v = [0.25, 0.80, 0.55, 0.95]


func _build_ui() -> void:
	var hbox := HBoxContainer.new()
	hbox.set_anchors_preset(Control.PRESET_FULL_RECT)
	hbox.add_theme_constant_override("separation", 12)
	add_child(hbox)

	var canvas_panel := PanelContainer.new()
	canvas_panel.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	canvas_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	canvas_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(Palette.PANEL_BG, Palette.PANEL_BORDER, 10, 1))
	hbox.add_child(canvas_panel)

	_canvas = Control.new()
	_canvas.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_canvas.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_canvas.draw.connect(_on_canvas_draw)
	_canvas.gui_input.connect(_on_canvas_input)
	canvas_panel.add_child(_canvas)

	var side_panel := PanelContainer.new()
	side_panel.custom_minimum_size = Vector2(288, 0)
	side_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	side_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(Palette.PANEL_BG, Palette.PANEL_BORDER, 10, 1))
	hbox.add_child(side_panel)
	sidebar_panel = side_panel

	var scroll := ScrollContainer.new()
	scroll.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	scroll.size_flags_vertical = Control.SIZE_EXPAND_FILL
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	side_panel.add_child(scroll)

	var col := VBoxContainer.new()
	col.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	col.add_theme_constant_override("separation", 10)
	scroll.add_child(col)

	col.add_child(Palette.make_section_header(
		"高效机制模式",
		Palette.CYAN,
		"为什么必须优化标准自注意力？",
		"标准自注意力需要构造 N×N 矩阵，面对医学长序列（WSI 病理全片、3D CT、长病历）会撞上显存与算力墙。",
		"[b][color=#38BDF8]三大破局路线[/color][/b]\n" +
		"1. [b]FlashAttention[/b]：不改变任何数学结果，利用 GPU 片上高速缓存 SRAM 分块计算 + 在线 Softmax，彻底避免把 N×N 矩阵写回慢速显存 HBM。\n" +
		"2. [b]稀疏与线性 / SSM[/b]：打破两两全连接，只关注局部滑窗 + 关键临床锚点，或如 Mamba 用定长隐状态线性扫描。\n" +
		"3. [b]MHA → GQA → MLA[/b]：压缩多头 K/V 表达，大幅降低长上下文推理时的 KV Cache 显存占用。"
	))

	_mode_opt = Palette.make_option_button()
	_mode_opt.add_item("① FlashAttention 分块", Mode.FLASH)
	_mode_opt.add_item("② 稀疏与线性 / SSM", Mode.SPARSE_SSM)
	_mode_opt.add_item("③ MHA → GQA → MLA", Mode.KV_ARCH)
	_mode_opt.selected = _mode
	_mode_opt.item_selected.connect(func(idx: int) -> void:
		_mode = idx
		_sync_mode_controls()
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	col.add_child(_mode_opt)

	col.add_child(Palette.make_section_header(
		"临床序列长度 N",
		Palette.GOLD,
		"医学基础模型的超长上下文挑战",
		"对比从门诊短病历到全切片病理图像（WSI）的序列长度爆炸效应。",
		"[b][color=#FB7185]O(N²) 显存墙的真实威力[/color][/b]\n" +
		"以 32 个注意力头、FP16 精度计算单层完整注意力矩阵：\n" +
		"• [b]512 tokens[/b]（门诊短病历）：仅 16 MB。\n" +
		"• [b]8K tokens[/b]（住院全病程）：4.0 GB。\n" +
		"• [b]32K tokens[/b]（3D CT 切片序列）：64.0 GB，单卡濒临爆显存。\n" +
		"• [b]128K tokens[/b]（WSI 病理全片）：高达 [color=#FB7185]1024 GB (1 TB)[/color]！标准注意力根本无法落盘。"
	))

	_seq_opt = Palette.make_option_button()
	for i in range(SEQ_PRESETS.size()):
		var sp: Dictionary = SEQ_PRESETS[i]
		_seq_opt.add_item("%s · %s" % [sp["tag"], sp["med"]], i)
	_seq_opt.selected = _seq_idx
	_seq_opt.item_selected.connect(func(idx: int) -> void:
		_seq_idx = idx
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	col.add_child(_seq_opt)

	# Mode 1 control: Sparse sliding window radius
	_win_box = VBoxContainer.new()
	_win_box.add_theme_constant_override("separation", 4)
	col.add_child(_win_box)

	var wh: Dictionary = Palette.make_param_header(
		"局部滑窗半径 w",
		Palette.CYAN,
		"局部滑窗 + 全局锚点",
		"只让每个词看附近 w 个邻居，同时保留少量全局枢纽词看全句。",
		"[b][color=#FBBF24]稀疏注意力[/color][/b]\n图像相邻像素或病历相邻句子的相关性最高。保留宽度 2w+1 的对角滑窗，再加上少数[color=#FBBF24]全局锚点[/color]（如主诊断、核心病灶 Token），即可用 O(N·w) 复杂度逼近全局感受野。"
	)
	_win_box.add_child(wh["row"])
	_win_val_lbl = wh["value_label"]
	_win_val_lbl.text = str(_win_radius)

	_win_slider = HSlider.new()
	_win_slider.min_value = 1.0
	_win_slider.max_value = 4.0
	_win_slider.step = 1.0
	_win_slider.value = float(_win_radius)
	_win_slider.value_changed.connect(func(v: float) -> void:
		_win_radius = int(v)
		_win_val_lbl.text = str(_win_radius)
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	_win_box.add_child(_win_slider)

	# Mode 2 control: KV architecture selector
	_kv_row = VBoxContainer.new()
	_kv_row.add_theme_constant_override("separation", 4)
	col.add_child(_kv_row)
	_kv_row.add_child(Palette.make_section_header(
		"多头 K/V 架构",
		Palette.EMERALD,
		"MHA → GQA → MQA → MLA 演进",
		"Llama-3 采用 GQA，DeepSeek-V2/V3 采用 MLA 低秩压缩，大幅削减长序列 KV 显存。",
		"[b][color=#38BDF8]从独立头到共享与低秩压缩[/color][/b]\n" +
		"• [b]MHA[/b]：每个 Q 头都有专属 K/V，显存最大。\n" +
		"• [b]GQA[/b]：将 Q 头分组共享 K/V，几乎不掉精度即可压缩 4×。\n" +
		"• [b]MQA[/b]：所有 Q 头共用 1 组 K/V，极省显存但表达略损。\n" +
		"• [b]MLA[/b]：先把隐藏态压缩为极窄潜向量 c_KV 缓存，推理时再即时升维还原多头 K/V，兼顾高精度与 16× 显存压缩。"
	))
	_kv_opt = Palette.make_option_button()
	for i in range(KV_ARCHS.size()):
		_kv_opt.add_item(str(KV_ARCHS[i]["name"]), i)
	_kv_opt.selected = _kv_idx
	_kv_opt.item_selected.connect(func(idx: int) -> void:
		_kv_idx = idx
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	_kv_row.add_child(_kv_opt)

	# Action buttons
	var btn_row := HBoxContainer.new()
	btn_row.add_theme_constant_override("separation", 6)
	col.add_child(btn_row)

	var step_btn := Button.new()
	step_btn.text = "单步推进"
	step_btn.focus_mode = Control.FOCUS_NONE
	step_btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	step_btn.pressed.connect(step_forward)
	btn_row.add_child(step_btn)

	var rst_btn := Button.new()
	rst_btn.text = "重置"
	rst_btn.focus_mode = Control.FOCUS_NONE
	rst_btn.pressed.connect(reset_lab)
	btn_row.add_child(rst_btn)

	_auto_btn = Button.new()
	_auto_btn.text = "▶ 自动演示"
	_auto_btn.toggle_mode = true
	_auto_btn.focus_mode = Control.FOCUS_NONE
	_auto_btn.toggled.connect(func(v: bool) -> void:
		_auto_demo = v
		_auto_timer = 0.0
		_auto_btn.text = "⏸ 暂停演示" if v else "▶ 自动演示"
	)
	col.add_child(_auto_btn)

	var sp_panel := PanelContainer.new()
	sp_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(Color(0.06, 0.09, 0.16, 0.92), Palette.PANEL_BORDER, 8, 1))
	col.add_child(sp_panel)

	_status_lbl = Label.new()
	_status_lbl.add_theme_font_size_override("font_size", 12)
	_status_lbl.add_theme_color_override("font_color", Palette.TEXT_MAIN)
	_status_lbl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	sp_panel.add_child(_status_lbl)

	_sync_mode_controls()


func _sync_mode_controls() -> void:
	_win_box.visible = (_mode == Mode.SPARSE_SSM)
	_kv_row.visible = (_mode == Mode.KV_ARCH)


func _recompute_flash_step() -> void:
	var row: Array = _flash_scores[_tile_i]
	var max_all := -1e9
	for j in range(4):
		max_all = maxf(max_all, float(row[j]))
	var denom := 0.0
	var num := 0.0
	for j in range(4):
		var w := exp(float(row[j]) - max_all)
		denom += w
		num += w * float(_flash_v[j])
	_exact_o = num / maxf(denom, 1e-9)

	var m := -1e9
	var l := 0.0
	var o := 0.0
	_last_alpha = 1.0
	for j in range(_tile_j + 1):
		var s_ij := float(row[j])
		var m_new := maxf(m, s_ij)
		var alpha := 0.0 if j == 0 else exp(m - m_new)
		var p_ij := exp(s_ij - m_new)
		var l_new := l * alpha + p_ij
		o = (o * l * alpha + p_ij * float(_flash_v[j])) / maxf(l_new, 1e-9)
		m = m_new
		l = l_new
		_last_alpha = alpha
	_running_m = m
	_running_l = l
	_running_o = o


func _process(delta: float) -> void:
	_pulse += delta * 2.4
	if _auto_demo:
		_auto_timer += delta
		var interval := 0.85 if _mode == Mode.FLASH else (0.75 if _mode == Mode.SPARSE_SSM else 1.55)
		if _auto_timer >= interval:
			_auto_timer = 0.0
			step_forward()
	_canvas.queue_redraw()


func step_forward() -> void:
	if _mode == Mode.FLASH:
		_tile_j += 1
		if _tile_j >= 4:
			_tile_j = 0
			_tile_i = (_tile_i + 1) % 4
		_recompute_flash_step()
		pulse_symbol("alpha", 0.55)
	elif _mode == Mode.SPARSE_SSM:
		_scan_t = (_scan_t + 1) % N_VIS
		pulse_symbol("ssm", 0.55)
	else:
		_kv_idx = (_kv_idx + 1) % KV_ARCHS.size()
		_kv_opt.selected = _kv_idx
		pulse_symbol("nkv", 0.55)
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func reset_lab() -> void:
	_auto_demo = false
	_auto_btn.set_pressed_no_signal(false)
	_auto_btn.text = "▶ 自动演示"
	_tile_i = 0
	_tile_j = 0
	_scan_t = 5
	_recompute_flash_step()
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func _hbm_std_gb(n: int) -> float:
	return 32.0 * float(n) * float(n) * 2.0 / 1073741824.0


func _hbm_flash_gb(n: int) -> float:
	return 4.0 * float(n) * 4096.0 * 2.0 / 1073741824.0


func _kv_cache_gb(n: int, ratio: float) -> float:
	return (32.0 * 2.0 * float(n) * 4096.0 * 2.0 / 1073741824.0) / maxf(ratio, 1.0)


func _fmt_mem(gb: float) -> String:
	if gb < 0.1:
		return "%.1f MB" % (gb * 1024.0)
	if gb >= 1000.0:
		return "%.2f TB" % (gb / 1024.0)
	return "%.2f GB" % gb


func _update_status() -> void:
	var n: int = int(SEQ_PRESETS[_seq_idx]["n"])
	var med: String = str(SEQ_PRESETS[_seq_idx]["med"])
	if _mode == Mode.FLASH:
		var std_g := _hbm_std_gb(n)
		var fl_g := _hbm_flash_gb(n)
		var err := absf(_running_o - _exact_o)
		var tail := "精确等价误差 = %.6f" % err if _tile_j == 3 else "在线修正中（还剩 %d 块）" % (3 - _tile_j)
		_status_lbl.text = "场景：%s（N=%s）\n当前 SRAM 块：Q%d × K%d,V%d\n标准 HBM：%s  |  Flash：%s\n%s" % [
			med, SEQ_PRESETS[_seq_idx]["tag"], _tile_i, _tile_j, _tile_j,
			_fmt_mem(std_g), _fmt_mem(fl_g), tail
		]
	elif _mode == Mode.SPARSE_SSM:
		var sparse_pairs := 0
		for r in range(N_VIS):
			for c in range(N_VIS):
				if abs(r - c) <= _win_radius or r == 0 or c == 0 or r == 5 or c == 5:
					sparse_pairs += 1
		var sp_pct := 100.0 * float(sparse_pairs) / float(N_VIS * N_VIS)
		_status_lbl.text = "扫描位置 t = %d / %d\nDense 全矩阵：100%% 边 · O(N²)\nSparse 滑窗+锚点：%.0f%% 边 · O(N·w)\nSSM / Mamba：定长隐状态 h_t · O(N)" % [
			_scan_t, N_VIS - 1, sp_pct
		]
	else:
		var ka: Dictionary = KV_ARCHS[_kv_idx]
		var kv_g := _kv_cache_gb(n, float(ka["ratio"]))
		_status_lbl.text = "架构：%s（%s）\n32 层 KV Cache（N=%s）：%s\n显存压缩倍率：%.1f×" % [
			ka["name"], ka["desc"], SEQ_PRESETS[_seq_idx]["tag"], _fmt_mem(kv_g), float(ka["ratio"])
		]


func _update_formula() -> void:
	var n: int = int(SEQ_PRESETS[_seq_idx]["n"])
	if _mode == Mode.FLASH:
		var tokens: Array = [
			{"key": "m", "text": "m_new = max(m, s_ij),  ", "color": Palette.HEX_CYAN},
			{"key": "alpha", "text": "l_new = e^(m - m_new)·l + e^(s_ij - m_new),  ", "color": Palette.HEX_GOLD},
			{"key": "mem", "text": "HBM = O(N)", "color": Palette.HEX_EMERALD},
		]
		var sub := "Tile(i=%d, j=%d):  m = %.2f  |  scale = %.3f  |  O_flash = %.4f  vs  O_exact = %.4f" % [
			_tile_i, _tile_j, _running_m, _last_alpha, _running_o, _exact_o
		]
		var detail := "[b][color=#38BDF8]一、Online Softmax 为何能分块而不掉精度？[/color][/b]\n" + \
			"传统 Softmax 必须先看完整行最大值 m 才能归一化，因此必须把完整 N×N 矩阵写进显存。\n" + \
			"FlashAttention 每读入一小块 K_j, V_j，就用修正系数 [color=#FBBF24]e^(m_old - m_new)[/color] 在线缩放之前累积的分母 l 与输出 O。\n\n" + \
			"[b][color=#34D399]二、数学完全等价，速度提升 3–5×[/color][/b]\n当这一行的最后一块扫完（j=3），在线结果 O_flash 与标准注意力 O_exact 误差严格归零。"
		emit_formula("FlashAttention · 在线分块", tokens, sub, "", "不物化 N×N 矩阵，利用高速 SRAM 分块实现精确 O(N) 显存注意力。", detail)
	elif _mode == Mode.SPARSE_SSM:
		var tokens: Array = [
			{"key": "sp", "text": "Sparse: O(N·w)   |   ", "color": Palette.HEX_GOLD},
			{"key": "ssm", "text": "SSM (Mamba): h_t = A_t·h_{t-1} + B_t·x_t,  ", "color": Palette.HEX_CYAN},
			{"key": "lin", "text": "O(N)", "color": Palette.HEX_EMERALD},
		]
		var sub := "N = %s  |  w = %d  |  scan step t = %d  |  Dense O(N^2) vs Linear O(N)" % [
			SEQ_PRESETS[_seq_idx]["tag"], _win_radius, _scan_t
		]
		var detail := "[b][color=#FBBF24]一、稀疏注意力（Longformer / BigBird）[/color][/b]\n" + \
			"每个 Token 只与附近 2w+1 个邻居交互，再通过全局锚点（如临床主诉、疑似病灶）远距广播，复杂度降至 O(N·w)。\n\n" + \
			"[b][color=#34D399]二、状态空间模型 SSM / Mamba[/color][/b]\n" + \
			"不再保留 N×N 两两交互表，而是用输入依赖的门控参数 (A_t, B_t) 把历史信息持续压缩进固定大小的隐状态 h_t，特别适合超长心电/基因/病理流。"
		emit_formula("稀疏注意力 & Mamba/SSM", tokens, sub, "", "对比全连接平方复杂度与滑窗稀疏、线性状态空间递归。", detail)
	else:
		var ka: Dictionary = KV_ARCHS[_kv_idx]
		var tokens: Array = [
			{"key": "kv", "text": "KV_Mem = 2·L·N·", "color": Palette.HEX_CYAN},
			{"key": "nkv", "text": "n_kv", "color": Palette.HEX_GOLD},
			{"key": "dh", "text": "·d_h    (MLA: c_t^KV = W^DKV·h_t)", "color": Palette.HEX_EMERALD},
		]
		var sub := "Arch = %s  |  N = %s  |  KV_Cache = %s  |  Compression = %.1fx" % [
			ka["name"], SEQ_PRESETS[_seq_idx]["tag"], _fmt_mem(_kv_cache_gb(n, float(ka["ratio"]))), float(ka["ratio"])
		]
		var detail := "[b][color=#38BDF8]为什么推理瓶颈常在 KV Cache？[/color][/b]\n" + \
			"自回归生成每吐一个词都要读取历史上所有层的 K 和 V 向量。减少 K/V 头数（GQA/MQA）或将 K/V 联合压成极窄低秩潜向量 c_t^KV（DeepSeek MLA），可直接把可支持的医学上下文长度扩大 4–16 倍。"
		emit_formula("GQA / MLA · KV 压缩", tokens, sub, "", "通过分组共享或低秩潜向量缓存大幅降低长序列 KV Cache。", detail)


func _on_canvas_input(event: InputEvent) -> void:
	if event is InputEventMouseButton and event.pressed and event.button_index == MOUSE_BUTTON_LEFT:
		step_forward()


func _on_canvas_draw() -> void:
	var sz := _canvas.size
	if sz.x < 40 or sz.y < 40:
		return
	if _mode == Mode.FLASH:
		_draw_flash(sz)
	elif _mode == Mode.SPARSE_SSM:
		_draw_sparse_ssm(sz)
	else:
		_draw_kv_arch(sz)


func _draw_flash(sz: Vector2) -> void:
	var pad := 16.0
	var col1_w := sz.x * 0.34
	var col2_w := sz.x * 0.34
	var col3_x := pad + col1_w + col2_w + 18.0
	var col3_w := sz.x - col3_x - pad

	# --- Panel 1: HBM ---
	var hbm_rect := Rect2(pad, 36.0, col1_w - 8.0, sz.y - 52.0)
	_canvas.draw_rect(hbm_rect, Color(0.07, 0.09, 0.16, 0.92), true)
	_canvas.draw_rect(hbm_rect, Palette.PANEL_BORDER, false, 1.5)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(pad, 24.0), "① 慢速显存 HBM（分块驻留，不存 N×N）", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.CYAN)

	var tile_h := minf((hbm_rect.size.y - 120.0) / 4.0, 42.0)
	var bx := hbm_rect.position.x + 14.0
	var by := hbm_rect.position.y + 34.0
	var bw := (hbm_rect.size.x - 44.0) / 3.0

	Palette.draw_text(_canvas, Palette.font_bold, Vector2(bx + 12, by - 10), "Q 分块", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.CYAN)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(bx + bw + 18, by - 10), "K,V 分块", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(bx + bw * 2.0 + 26, by - 10), "O 输出", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.EMERALD)

	var active_q_pos := Vector2.ZERO
	var active_kv_pos := Vector2.ZERO

	for i in range(4):
		var ty := by + float(i) * (tile_h + 6.0)
		var qr := Rect2(bx, ty, bw, tile_h)
		var is_q := (i == _tile_i)
		_canvas.draw_rect(qr, Color(0.12, 0.34, 0.48, 0.95) if is_q else Color(0.09, 0.14, 0.22, 0.9), true)
		_canvas.draw_rect(qr, Palette.CYAN if is_q else Palette.PANEL_BORDER, false, 2.0 if is_q else 1.0)
		Palette.draw_text(_canvas, Palette.font_bold, qr.position + Vector2(8, tile_h * 0.62), "Q_%d" % i, HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color.WHITE if is_q else Palette.TEXT_MUTED)
		if is_q:
			active_q_pos = qr.position + Vector2(qr.size.x, qr.size.y * 0.5)

		var kvr := Rect2(bx + bw + 10.0, ty, bw, tile_h)
		var is_kv := (i == _tile_j)
		_canvas.draw_rect(kvr, Color(0.42, 0.30, 0.08, 0.95) if is_kv else Color(0.09, 0.14, 0.22, 0.9), true)
		_canvas.draw_rect(kvr, Palette.GOLD if is_kv else Palette.PANEL_BORDER, false, 2.0 if is_kv else 1.0)
		Palette.draw_text(_canvas, Palette.font_bold, kvr.position + Vector2(6, tile_h * 0.62), "K_%d V_%d" % [i, i], HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color.WHITE if is_kv else Palette.TEXT_MUTED)
		if is_kv:
			active_kv_pos = kvr.position + Vector2(kvr.size.x, kvr.size.y * 0.5)

		var orr := Rect2(bx + bw * 2.0 + 20.0, ty, bw, tile_h)
		var done_row := (i < _tile_i) or (i == _tile_i and _tile_j == 3)
		var o_col := Color(0.10, 0.34, 0.24, 0.95) if done_row else (Color(0.14, 0.24, 0.30, 0.95) if is_q else Color(0.09, 0.14, 0.22, 0.9))
		_canvas.draw_rect(orr, o_col, true)
		_canvas.draw_rect(orr, Palette.EMERALD if (done_row or is_q) else Palette.PANEL_BORDER, false, 2.0 if is_q else 1.0)
		Palette.draw_text(_canvas, Palette.font_bold, orr.position + Vector2(8, tile_h * 0.62), "O_%d" % i, HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color.WHITE if (done_row or is_q) else Palette.TEXT_MUTED)

	# Crossed-out N x N warning box
	var nx_rect := Rect2(bx, hbm_rect.position.y + hbm_rect.size.y - 68.0, hbm_rect.size.x - 28.0, 52.0)
	_canvas.draw_rect(nx_rect, Color(0.22, 0.07, 0.11, 0.55), true)
	_canvas.draw_rect(nx_rect, Color(Palette.CORAL.r, Palette.CORAL.g, Palette.CORAL.b, 0.65), false, 1.2)
	_canvas.draw_line(nx_rect.position + Vector2(8, 8), nx_rect.position + Vector2(nx_rect.size.x - 8, nx_rect.size.y - 8), Color(Palette.CORAL.r, Palette.CORAL.g, Palette.CORAL.b, 0.45), 2.0)
	Palette.draw_text(_canvas, Palette.font_bold, nx_rect.position + Vector2(10, 22), "✕ 完整 N×N 矩阵永不写入 HBM", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CORAL)
	Palette.draw_text(_canvas, Palette.font_ui, nx_rect.position + Vector2(10, 40), "彻底省去最慢的显存读写瓶颈", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_MUTED)

	# --- Panel 2: Fast On-Chip SRAM ---
	var sram_x := pad + col1_w + 6.0
	var sram_rect := Rect2(sram_x, 36.0, col2_w - 8.0, sz.y - 52.0)
	_canvas.draw_rect(sram_rect, Color(0.06, 0.14, 0.20, 0.94), true)
	_canvas.draw_rect(sram_rect, Palette.CYAN, false, 2.0)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(sram_x, 24.0), "② 片上高速 SRAM（在线分块计算）", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.GOLD)

	var sram_in_y := sram_rect.position.y + 72.0
	var t_pkt := fmod(_pulse * 0.55, 1.0)
	var p_q_end := Vector2(sram_rect.position.x + 10.0, sram_in_y)
	var p_kv_end := Vector2(sram_rect.position.x + 10.0, sram_in_y + 38.0)
	_canvas.draw_line(active_q_pos, p_q_end, Color(Palette.CYAN.r, Palette.CYAN.g, Palette.CYAN.b, 0.5), 1.6, true)
	_canvas.draw_line(active_kv_pos, p_kv_end, Color(Palette.GOLD.r, Palette.GOLD.g, Palette.GOLD.b, 0.5), 1.6, true)
	Palette.draw_glow_dot(_canvas, active_q_pos.lerp(p_q_end, t_pkt), 4.5, Palette.CYAN)
	Palette.draw_glow_dot(_canvas, active_kv_pos.lerp(p_kv_end, t_pkt), 4.5, Palette.GOLD)

	var gx := sram_rect.position.x + 22.0
	var gy := sram_rect.position.y + 34.0
	var cell := minf((sram_rect.size.x - 44.0) / 4.0, 34.0)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(gx, gy - 10), "分块遍历进度（每次仅 1 格在 SRAM）", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_MUTED)
	for r in range(4):
		for c in range(4):
			var cr := Rect2(gx + float(c) * (cell + 4.0), gy + float(r) * (cell + 4.0), cell, cell)
			var active := (r == _tile_i and c == _tile_j)
			var done := (r < _tile_i) or (r == _tile_i and c < _tile_j)
			var fill := Color(0.22, 0.62, 0.85, 0.92) if active else (Color(0.11, 0.36, 0.28, 0.72) if done else Color(0.08, 0.11, 0.18, 0.85))
			_canvas.draw_rect(cr, fill, true)
			_canvas.draw_rect(cr, Palette.GOLD if active else Palette.PANEL_BORDER, false, 2.0 if active else 1.0)
			var sv := float(_flash_scores[r][c])
			Palette.draw_text(_canvas, Palette.font_math, cr.position + Vector2(4, cell * 0.62), "%.1f" % sv, HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Color.WHITE if (active or done) else Palette.TEXT_DIM)

	var sm_y := gy + 4.0 * (cell + 4.0) + 18.0
	var sm_rect := Rect2(gx, sm_y, sram_rect.size.x - 44.0, maxf(115.0, sram_rect.position.y + sram_rect.size.y - sm_y - 16.0))
	_canvas.draw_rect(sm_rect, Color(0.05, 0.08, 0.14, 0.92), true)
	_canvas.draw_rect(sm_rect, Palette.EMERALD, false, 1.3)
	Palette.draw_text(_canvas, Palette.font_bold, sm_rect.position + Vector2(10, 22), "Online Softmax 实时累加器", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.EMERALD)
	Palette.draw_text(_canvas, Palette.font_math, sm_rect.position + Vector2(10, 44), "m_i (running max) = %.2f" % _running_m, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.CYAN)
	Palette.draw_text(_canvas, Palette.font_math, sm_rect.position + Vector2(10, 64), "rescale e^(dm)    = %.3f" % _last_alpha, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD)
	Palette.draw_text(_canvas, Palette.font_math, sm_rect.position + Vector2(10, 84), "O_flash = %.4f" % _running_o, HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color.WHITE)
	Palette.draw_text(_canvas, Palette.font_math, sm_rect.position + Vector2(10, 104), "O_exact = %.4f  (diff=%.5f)" % [_exact_o, absf(_running_o - _exact_o)], HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.EMERALD if _tile_j == 3 else Palette.TEXT_MUTED)

	# --- Panel 3: HBM Memory Wall ---
	var chart_rect := Rect2(col3_x, 36.0, col3_w, sz.y - 52.0)
	_canvas.draw_rect(chart_rect, Color(0.07, 0.09, 0.16, 0.92), true)
	_canvas.draw_rect(chart_rect, Palette.PANEL_BORDER, false, 1.5)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(col3_x, 24.0), "③ 显存墙对比（对数刻度）", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.CORAL)

	var bar_top := chart_rect.position.y + 38.0
	var row_h := (chart_rect.size.y - 68.0) / 4.0
	for idx in range(SEQ_PRESETS.size()):
		var sp: Dictionary = SEQ_PRESETS[idx]
		var n: int = int(sp["n"])
		var std_g := _hbm_std_gb(n)
		var fl_g := _hbm_flash_gb(n)
		var ry := bar_top + float(idx) * row_h
		var is_sel := (idx == _seq_idx)
		if is_sel:
			_canvas.draw_rect(Rect2(chart_rect.position.x + 6, ry - 12, chart_rect.size.x - 12, row_h - 6), Color(0.12, 0.22, 0.34, 0.45), true)
		Palette.draw_text(_canvas, Palette.font_bold, Vector2(chart_rect.position.x + 12, ry + 4), "%s · %s" % [sp["tag"], sp["med"]], HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color.WHITE if is_sel else Palette.TEXT_MUTED)

		var max_bw := chart_rect.size.x - 24.0
		var frac_std := clampf((log(maxf(std_g, 0.01)) / log(10.0) + 2.0) / 5.1, 0.05, 1.0)
		var frac_fl := clampf((log(maxf(fl_g, 0.01)) / log(10.0) + 2.0) / 5.1, 0.05, 1.0)

		var r_std := Rect2(chart_rect.position.x + 12, ry + 12, max_bw * frac_std, 13.0)
		_canvas.draw_rect(r_std, Palette.CORAL if std_g > 60.0 else Color(0.95, 0.45, 0.52, 0.85), true)
		var std_lbl := "标准 " + _fmt_mem(std_g) + (" [OOM]" if std_g > 80.0 else "")
		Palette.draw_text(_canvas, Palette.font_math, Vector2(chart_rect.position.x + 16, ry + 23), std_lbl, HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Color.WHITE)

		var r_fl := Rect2(chart_rect.position.x + 12, ry + 28, max_bw * frac_fl, 13.0)
		_canvas.draw_rect(r_fl, Palette.EMERALD, true)
		Palette.draw_text(_canvas, Palette.font_math, Vector2(chart_rect.position.x + 16, ry + 39), "Flash " + _fmt_mem(fl_g), HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Color.WHITE)


func _draw_sparse_ssm(sz: Vector2) -> void:
	var pad := 16.0
	var col_w := (sz.x - pad * 4.0) / 3.0
	var top_y := 42.0
	var box_h := sz.y - top_y - 18.0

	var titles := [
		"① Dense 全注意力 O(N²)",
		"② 滑窗 + 锚点稀疏 O(N·w)",
		"③ Linear / SSM (Mamba) O(N)",
	]
	var cols := [Palette.CORAL, Palette.GOLD, Palette.EMERALD]

	for panel_i in range(3):
		var px := pad + float(panel_i) * (col_w + pad)
		var rect := Rect2(px, top_y, col_w, box_h)
		_canvas.draw_rect(rect, Color(0.07, 0.09, 0.16, 0.92), true)
		_canvas.draw_rect(rect, cols[panel_i], false, 1.5)
		Palette.draw_text(_canvas, Palette.font_bold, Vector2(px, 26.0), titles[panel_i], HORIZONTAL_ALIGNMENT_LEFT, -1, 12, cols[panel_i])

		if panel_i < 2:
			var grid_sz := minf(col_w - 28.0, box_h - 110.0)
			var gx := px + (col_w - grid_sz) * 0.5
			var gy := top_y + 18.0
			var cell := grid_sz / float(N_VIS)
			for r in range(N_VIS):
				for c in range(N_VIS):
					var cr := Rect2(gx + float(c) * cell + 1.0, gy + float(r) * cell + 1.0, cell - 2.0, cell - 2.0)
					var on := true
					var is_global := false
					if panel_i == 1:
						is_global = (r == 0 or c == 0 or r == 5 or c == 5)
						on = (abs(r - c) <= _win_radius) or is_global
					var is_cur := (r == _scan_t)
					var fill := Color(0.10, 0.13, 0.20, 0.45)
					if on:
						if panel_i == 0:
							fill = Color(0.95, 0.38, 0.48, 0.90) if is_cur else Color(0.75, 0.28, 0.38, 0.48)
						else:
							if is_global:
								fill = Color(0.98, 0.78, 0.20, 0.92) if is_cur else Color(0.88, 0.65, 0.16, 0.62)
							else:
								fill = Color(0.22, 0.78, 0.95, 0.92) if is_cur else Color(0.18, 0.55, 0.75, 0.58)
					_canvas.draw_rect(cr, fill, true)

			var note_y := gy + grid_sz + 24.0
			if panel_i == 0:
				Palette.draw_text(_canvas, Palette.font_bold, Vector2(px + 12, note_y), "两两全连接，无死角", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.TEXT_MAIN)
				Palette.draw_text(_canvas, Palette.font_ui, Vector2(px + 12, note_y + 20), "但 N 翻倍时计算与显存暴涨 4×", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.CORAL)
			else:
				Palette.draw_text(_canvas, Palette.font_bold, Vector2(px + 12, note_y), "青=局部滑窗  金=全局病灶锚点", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_MAIN)
				Palette.draw_text(_canvas, Palette.font_ui, Vector2(px + 12, note_y + 20), "大幅裁减空白区域，保留关键远距连接", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD)
		else:
			var cx := px + col_w * 0.5
			var state_r := Rect2(cx - 56.0, top_y + 42.0, 112.0, 56.0)
			var glow := 0.5 + 0.5 * sin(_pulse * 2.0)
			_canvas.draw_rect(state_r, Color(0.08, 0.28, 0.22, 0.95), true)
			_canvas.draw_rect(state_r, Palette.EMERALD.lerp(Color.WHITE, glow * 0.35), false, 2.2)
			Palette.draw_text(_canvas, Palette.font_bold, state_r.position + Vector2(14, 24), "定长隐状态 h_%d" % _scan_t, HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color.WHITE)
			Palette.draw_text(_canvas, Palette.font_math, state_r.position + Vector2(14, 44), "Size = O(1) 恒定", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.EMERALD)

			var loop_pts := PackedVector2Array([
				Vector2(state_r.position.x + state_r.size.x, state_r.position.y + 18),
				Vector2(state_r.position.x + state_r.size.x + 22, state_r.position.y + 18),
				Vector2(state_r.position.x + state_r.size.x + 22, state_r.position.y + 42),
				Vector2(state_r.position.x + state_r.size.x, state_r.position.y + 42),
			])
			Palette.draw_glow_polyline(_canvas, loop_pts, Palette.EMERALD, 2.0, 0.25)
			Palette.draw_text(_canvas, Palette.font_math, Vector2(state_r.position.x + state_r.size.x + 4, state_r.position.y + 12), "A_t", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.EMERALD)

			var ty := top_y + 150.0
			var tw := (col_w - 28.0) / float(N_VIS)
			for t in range(N_VIS):
				var tr := Rect2(px + 14.0 + float(t) * tw, ty, tw - 2.0, 28.0)
				var active := (t == _scan_t)
				var past := (t < _scan_t)
				var col := Palette.EMERALD if active else (Color(0.14, 0.32, 0.28, 0.75) if past else Color(0.09, 0.13, 0.20, 0.85))
				_canvas.draw_rect(tr, col, true)
				_canvas.draw_rect(tr, Palette.GOLD if active else Palette.PANEL_BORDER, false, 1.5 if active else 1.0)
				if active:
					var src := tr.position + Vector2(tr.size.x * 0.5, 0.0)
					var dst := Vector2(cx, state_r.position.y + state_r.size.y)
					Palette.draw_glow_line(_canvas, src, dst, Palette.GOLD, 2.2)
					Palette.draw_text(_canvas, Palette.font_math, src.lerp(dst, 0.5) + Vector2(8, 0), "B_t·x_%d" % t, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD)

			var ny := ty + 54.0
			Palette.draw_text(_canvas, Palette.font_bold, Vector2(px + 12, ny), "选择性门控压缩历史", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.TEXT_MAIN)
			Palette.draw_text(_canvas, Palette.font_ui, Vector2(px + 12, ny + 22), "不再存 N×N 表格，线性扩展至百万长序列", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.EMERALD)
			Palette.draw_text(_canvas, Palette.font_ui, Vector2(px + 12, ny + 42), "适合心电 ECG / 基因序列 / 病理流", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_MUTED)


func _draw_kv_arch(sz: Vector2) -> void:
	var pad := 18.0
	var top_h := sz.y * 0.60
	var ka: Dictionary = KV_ARCHS[_kv_idx]
	var arch_name: String = str(ka["name"])
	var n_kv: int = int(ka["kv_heads"])

	Palette.draw_text(_canvas, Palette.font_bold, Vector2(pad, 24.0), "多头 K/V 显存压缩架构：%s（%s）" % [arch_name, ka["desc"]], HORIZONTAL_ALIGNMENT_LEFT, -1, 14, Palette.CYAN)

	var q_y := 52.0
	var uw := sz.x - pad * 2.0
	var qw := minf((uw - 7.0 * 10.0) / 8.0, 82.0)
	var qgap := (uw - qw * 8.0) / 7.0
	var q_centers: Array[Vector2] = []
	for i in range(8):
		var rx := pad + float(i) * (qw + qgap)
		var r := Rect2(rx, q_y, qw, 36.0)
		_canvas.draw_rect(r, Color(0.10, 0.28, 0.42, 0.95), true)
		_canvas.draw_rect(r, Palette.CYAN, false, 1.6)
		Palette.draw_text(_canvas, Palette.font_bold, r.position + Vector2(10, 23), "Q_%d" % i, HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Color.WHITE)
		q_centers.append(Vector2(rx + qw * 0.5, q_y + 36.0))

	var kv_y := top_h - 54.0
	if arch_name == "MLA":
		var cw := 210.0
		var cr := Rect2(sz.x * 0.5 - cw * 0.5, kv_y - 6.0, cw, 48.0)
		_canvas.draw_rect(cr, Color(0.38, 0.27, 0.08, 0.96), true)
		_canvas.draw_rect(cr, Palette.GOLD, false, 2.2)
		Palette.draw_text(_canvas, Palette.font_bold, cr.position + Vector2(18, 22), "低秩潜向量 c_t^KV", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Color.WHITE)
		Palette.draw_text(_canvas, Palette.font_math, cr.position + Vector2(28, 40), "仅缓存窄潜空间 · 16×压缩", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.GOLD)
		var dst := Vector2(sz.x * 0.5, cr.position.y)
		for i in range(8):
			Palette.draw_glow_line(_canvas, q_centers[i], dst, Palette.GOLD, 1.8)
	else:
		var group_sz := 8 / maxi(n_kv, 1)
		var kvw := minf(110.0, (uw - float(maxi(n_kv - 1, 0)) * 16.0) / float(n_kv))
		var total_w := kvw * float(n_kv) + float(maxi(n_kv - 1, 0)) * 22.0
		var start_x := (sz.x - total_w) * 0.5
		for k in range(n_kv):
			var kx := start_x + float(k) * (kvw + 22.0)
			var kr := Rect2(kx, kv_y, kvw, 40.0)
			var col := Palette.EMERALD if arch_name == "GQA" else (Palette.VIOLET if arch_name == "MQA" else Palette.CORAL)
			_canvas.draw_rect(kr, Color(col.r * 0.28, col.g * 0.28, col.b * 0.28, 0.95), true)
			_canvas.draw_rect(kr, col, false, 1.8)
			Palette.draw_text(_canvas, Palette.font_bold, kr.position + Vector2(12, 25), "K_%d, V_%d" % [k, k], HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color.WHITE)
			var dst := Vector2(kx + kvw * 0.5, kv_y)
			for q in range(k * group_sz, (k + 1) * group_sz):
				Palette.draw_glow_line(_canvas, q_centers[q], dst, col, 1.8)

	var b_top := top_h + 14.0
	var b_rect := Rect2(pad, b_top, sz.x - pad * 2.0, sz.y - b_top - 12.0)
	_canvas.draw_rect(b_rect, Color(0.06, 0.09, 0.16, 0.92), true)
	_canvas.draw_rect(b_rect, Palette.PANEL_BORDER, false, 1.4)
	var n: int = int(SEQ_PRESETS[_seq_idx]["n"])
	Palette.draw_text(_canvas, Palette.font_bold, b_rect.position + Vector2(12, 20), "同长度对比（N = %s · %s，32层模型 KV Cache 显存）" % [SEQ_PRESETS[_seq_idx]["tag"], SEQ_PRESETS[_seq_idx]["med"]], HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.TEXT_MAIN)

	var max_kv := _kv_cache_gb(n, 1.0)
	var bar_max_w := b_rect.size.x - 200.0
	var row_step := (b_rect.size.y - 34.0) / 4.0
	var a_cols := [Palette.CORAL, Palette.EMERALD, Palette.VIOLET, Palette.GOLD]
	for idx in range(KV_ARCHS.size()):
		var item: Dictionary = KV_ARCHS[idx]
		var gb := _kv_cache_gb(n, float(item["ratio"]))
		var frac := clampf(gb / maxf(max_kv, 0.001), 0.04, 1.0)
		var ry := b_rect.position.y + 30.0 + float(idx) * row_step
		var active := (idx == _kv_idx)
		Palette.draw_text(_canvas, Palette.font_bold, Vector2(b_rect.position.x + 14, ry + 13), str(item["name"]), HORIZONTAL_ALIGNMENT_LEFT, -1, 12, a_cols[idx] if active else Palette.TEXT_MUTED)
		var br := Rect2(b_rect.position.x + 76, ry + 2, bar_max_w * frac, maxf(13.0, row_step - 9.0))
		_canvas.draw_rect(br, a_cols[idx] if active else Color(a_cols[idx].r, a_cols[idx].g, a_cols[idx].b, 0.45), true)
		if active:
			_canvas.draw_rect(br, Color.WHITE, false, 1.6)
		Palette.draw_text(_canvas, Palette.font_math, Vector2(br.position.x + br.size.x + 8, ry + 13), "%s (%.0f×)" % [_fmt_mem(gb), float(item["ratio"])], HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color.WHITE if active else Palette.TEXT_MUTED)
