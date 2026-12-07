extends LabBase
## Lab 2.2: Sequence Models — RNN Unrolling, BPTT Vanishing/Exploding Gradients
## vs LSTM Additive Cell-State Highway.

enum ArchMode { RNN, LSTM }

var _canvas: Control
var _arch_opt: OptionButton
var _len_slider: HSlider
var _len_lbl: Label
var _wh_slider: HSlider
var _wh_lbl: Label
var _fg_slider: HSlider
var _fg_lbl: Label
var _ig_slider: HSlider
var _ig_lbl: Label
var _rnn_box: VBoxContainer
var _lstm_box: VBoxContainer
var _auto_btn: Button
var _stats_rtl: RichTextLabel
var _auto_demo: bool = false
var _auto_timer: float = 0.0

var _arch: int = ArchMode.RNN
var _seq_len: int = 8
var _w_h: float = 0.72
var _f_gate: float = 0.95
var _i_gate: float = 0.90

# Computed forward memory & backward gradient per timestep (0..T-1)
var _mem_vals: PackedFloat64Array = PackedFloat64Array()
var _cell_vals: PackedFloat64Array = PackedFloat64Array()
var _grad_vals: PackedFloat64Array = PackedFloat64Array()

# Pulse animation
var _pulse_dir: int = 0       # +1 forward, -1 backward
var _pulse_pos: float = 0.0   # 0 .. T-1
var _demo_step: int = 0

const SAMPLE_TOKENS: Array[String] = [
	"过敏史", "患者", "入院", "体温", "正常", "胸片", "复查", "血压", "平稳", "用药"
]


func get_lab_id() -> String:
	return "lab_07"


func get_lab_title() -> String:
	return "2.2 序列模型 · RNN 与 LSTM"


func _ready() -> void:
	_build_ui()
	_recompute()
	_trigger_pulse(-1)


func _build_ui() -> void:
	var hbox := HBoxContainer.new()
	hbox.set_anchors_preset(Control.PRESET_FULL_RECT)
	hbox.add_theme_constant_override("separation", 10)
	add_child(hbox)

	# --- Left: Unrolled Sequence + BPTT Gradient Chart Canvas ---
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
	_canvas.draw.connect(_on_canvas_draw)
	wrap.add_child(_canvas)

	var c_help := HelpBadge.new(
		"如何看懂展开时间线与梯度条形图",
		"上方展示时间步记忆传递；下方展示从末尾 t=T 反向传回每个时间步的梯度强度。",
		"[b][color=#38BDF8]上下两区联动解读[/color][/b]\n• [b]上半区（时间步展开）[/b]：在第 1 步输入关键记忆信号（如「过敏史」x₁=1.0），观察它经过多少步后到达末尾「用药」。\n• [b]下半区（BPTT 梯度强度）[/b]：显示末步误差对第 t 步隐状态的导数 |∂h_T/∂h_t|（LSTM 为 |∂C_T/∂C_t|）。\n  - 若第 1 步柱子几乎归零，说明模型[color=#FB7185]学不到早期关键上下文[/color]（梯度消失）！\n  - 切换为 LSTM 后，梯度直接走上方翠绿细胞高速公路无损传回 t=1。"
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
	svb.add_theme_constant_override("separation", 8)
	scroll.add_child(svb)

	svb.add_child(Palette.make_section_header(
		"序列网络架构", Palette.CYAN,
		"Vanilla RNN vs LSTM",
		"对比普通循环连接与 LSTM 加法细胞高速公路在长序列上的梯度留存能力。",
		"• [color=#38BDF8][b]Vanilla RNN[/b][/color]：每一步都要乘循环权重 W_h 再过 tanh 挤压，反向传播连乘 T 次，极易指数消失或爆炸。\n• [color=#34D399][b]LSTM[/b][/color]：额外开辟一条线性加法「细胞状态高速公路 C_t」，通过可学习的遗忘门 f_t 决定保留多少历史，只要 f_t 接近 1，梯度就能畅通无阻。"
	))

	_arch_opt = Palette.make_option_button()
	_arch_opt.add_item("① Vanilla RNN", ArchMode.RNN)
	_arch_opt.add_item("② LSTM 细胞高速公路", ArchMode.LSTM)
	_arch_opt.select(ArchMode.RNN)
	_arch_opt.item_selected.connect(func(idx: int) -> void:
		_arch = idx
		_rnn_box.visible = (_arch == ArchMode.RNN)
		_lstm_box.visible = (_arch == ArchMode.LSTM)
		_recompute()
		_trigger_pulse(-1)
		pulse_symbol("core", 0.85)
	)
	svb.add_child(_arch_opt)

	var len_hdr := Palette.make_param_header(
		"序列长度 T", Palette.VIOLET,
		"时间步跨度 T",
		"拉长序列步数 T，直观感受指数级衰减 (W_h)^T 的威力。",
		"哪怕每一步只衰减到 0.7 倍，经过 T=10 步后，0.7¹⁰ ≈ 0.028，信号只剩不到 3%——这就是为什么纯 RNN 很难处理长文本或长时程病历，也是后来 Transformer 注意力机制诞生的直接动因！"
	)
	svb.add_child(len_hdr["row"])
	_len_lbl = len_hdr["value_label"]

	_len_slider = HSlider.new()
	_len_slider.min_value = 5
	_len_slider.max_value = 10
	_len_slider.step = 1
	_len_slider.value = _seq_len
	_len_slider.value_changed.connect(func(v: float) -> void:
		_seq_len = int(v)
		_recompute()
	)
	svb.add_child(_len_slider)

	svb.add_child(HSeparator.new())

	# RNN parameter box
	_rnn_box = VBoxContainer.new()
	_rnn_box.add_theme_constant_override("separation", 6)
	svb.add_child(_rnn_box)

	var wh_hdr := Palette.make_param_header(
		"循环权重 W_h", Palette.GOLD,
		"循环权重与梯度消失/爆炸",
		"拖动 W_h 跨越 1.0 临界点：小于 1 梯度消失，大于 1 梯度爆炸！",
		"在 BPTT 反向传播中，每往回退一步梯度都要乘一次 W_h·tanh'(z)。\n• 拖到 [b]0.60[/b]：梯度呈指数跌向 0（[color=#FB7185]梯度消失[/color]）。\n• 拖到 [b]1.55[/b]：梯度一路翻倍冲出天际（[color=#FBBF24]梯度爆炸[/color]）。"
	)
	_rnn_box.add_child(wh_hdr["row"])
	_wh_lbl = wh_hdr["value_label"]

	_wh_slider = HSlider.new()
	_wh_slider.min_value = 0.25
	_wh_slider.max_value = 1.85
	_wh_slider.step = 0.05
	_wh_slider.value = _w_h
	_wh_slider.value_changed.connect(func(v: float) -> void:
		_w_h = v
		_recompute()
		pulse_symbol("wh", 0.7)
	)
	_rnn_box.add_child(_wh_slider)

	# LSTM parameter box
	_lstm_box = VBoxContainer.new()
	_lstm_box.visible = false
	_lstm_box.add_theme_constant_override("separation", 6)
	svb.add_child(_lstm_box)

	var fg_hdr := Palette.make_param_header(
		"遗忘门 f_t", Palette.EMERALD,
		"LSTM 遗忘门 f_t",
		"控制细胞高速公路保留多少历史记忆：f_t→1 完整保留，f_t→0 清空记忆。",
		"细胞更新公式 C_t = f_t ⊙ C_{t-1} + i_t ⊙ C̃_t。\n反向传播时 ∂C_t/∂C_{t-1} ≈ f_t，不再经过 tanh 压缩，因此只要模型把关键信息的 f_t 学到接近 1.0，梯度就能直接传回几十步之前！"
	)
	_lstm_box.add_child(fg_hdr["row"])
	_fg_lbl = fg_hdr["value_label"]

	_fg_slider = HSlider.new()
	_fg_slider.min_value = 0.15
	_fg_slider.max_value = 1.00
	_fg_slider.step = 0.01
	_fg_slider.value = _f_gate
	_fg_slider.value_changed.connect(func(v: float) -> void:
		_f_gate = v
		_recompute()
		pulse_symbol("fg", 0.7)
	)
	_lstm_box.add_child(_fg_slider)

	var ig_hdr := Palette.make_param_header("输入门 i_t", Palette.CYAN)
	_lstm_box.add_child(ig_hdr["row"])
	_ig_lbl = ig_hdr["value_label"]

	_ig_slider = HSlider.new()
	_ig_slider.min_value = 0.10
	_ig_slider.max_value = 1.00
	_ig_slider.step = 0.05
	_ig_slider.value = _i_gate
	_ig_slider.value_changed.connect(func(v: float) -> void:
		_i_gate = v
		_recompute()
		pulse_symbol("ig", 0.7)
	)
	_lstm_box.add_child(_ig_slider)

	svb.add_child(HSeparator.new())
	var btn_row := HBoxContainer.new()
	btn_row.add_theme_constant_override("separation", 6)
	svb.add_child(btn_row)

	var b_fwd := Button.new()
	b_fwd.text = "前向记忆 →"
	b_fwd.focus_mode = Control.FOCUS_NONE
	b_fwd.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	b_fwd.pressed.connect(func() -> void: _trigger_pulse(1))
	btn_row.add_child(b_fwd)

	var b_bwd := Button.new()
	b_bwd.text = "← 反向梯度"
	b_bwd.focus_mode = Control.FOCUS_NONE
	b_bwd.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	b_bwd.pressed.connect(func() -> void: _trigger_pulse(-1))
	btn_row.add_child(b_bwd)

	var demo_row := HBoxContainer.new()
	demo_row.add_theme_constant_override("separation", 6)
	svb.add_child(demo_row)

	var b_demo := Button.new()
	b_demo.text = "切换对比"
	b_demo.focus_mode = Control.FOCUS_NONE
	b_demo.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	b_demo.pressed.connect(step_forward)
	demo_row.add_child(b_demo)

	_auto_btn = Button.new()
	_auto_btn.text = "▶ 自动演示"
	_auto_btn.toggle_mode = true
	_auto_btn.focus_mode = Control.FOCUS_NONE
	_auto_btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_auto_btn.toggled.connect(func(v: bool) -> void:
		_auto_demo = v
		_auto_timer = 0.0
		_auto_btn.text = "⏸ 暂停" if v else "▶ 自动演示"
		if v:
			step_forward()
	)
	demo_row.add_child(_auto_btn)

	svb.add_child(HSeparator.new())
	svb.add_child(Palette.make_section_label("长程记忆与梯度诊断", Palette.CORAL))

	_stats_rtl = RichTextLabel.new()
	_stats_rtl.bbcode_enabled = true
	_stats_rtl.fit_content = true
	_stats_rtl.scroll_active = false
	_stats_rtl.add_theme_font_override("normal_font", Palette.font_math)
	_stats_rtl.add_theme_font_size_override("normal_font_size", 12)
	svb.add_child(_stats_rtl)


func _recompute() -> void:
	_len_lbl.text = "T = %d" % _seq_len
	_wh_lbl.text = "%.2f" % _w_h
	_fg_lbl.text = "%.2f" % _f_gate
	_ig_lbl.text = "%.2f" % _i_gate

	_mem_vals.resize(_seq_len)
	_cell_vals.resize(_seq_len)
	_grad_vals.resize(_seq_len)

	if _arch == ArchMode.RNN:
		var h := 0.0
		var local_derivs := PackedFloat64Array()
		local_derivs.resize(_seq_len)
		for t in range(_seq_len):
			var x_t := 1.0 if t == 0 else 0.0
			var z := _w_h * h + 1.15 * x_t
			h = tanh(z)
			_mem_vals[t] = h
			_cell_vals[t] = 0.0
			local_derivs[t] = maxf(0.05, 1.0 - h * h)
		# Backward BPTT gradient magnitude |dh_T / dh_t|
		var g := 1.0
		_grad_vals[_seq_len - 1] = 1.0
		for t in range(_seq_len - 2, -1, -1):
			g *= absf(_w_h) * float(local_derivs[t + 1])
			_grad_vals[t] = minf(g, 99.9)
	else:
		var c := 0.0
		for t in range(_seq_len):
			var x_t := 1.0 if t == 0 else 0.0
			c = _f_gate * c + _i_gate * tanh(1.2 * x_t)
			_cell_vals[t] = c
			_mem_vals[t] = 0.85 * tanh(c)
		var g := 1.0
		_grad_vals[_seq_len - 1] = 1.0
		for t in range(_seq_len - 2, -1, -1):
			g *= _f_gate
			_grad_vals[t] = g

	_update_stats_and_formula()
	_canvas.queue_redraw()


func _trigger_pulse(dir: int) -> void:
	_pulse_dir = dir
	_pulse_pos = 0.0 if dir > 0 else float(_seq_len - 1)


func step_forward() -> void:
	# Smooth classroom storytelling cycle: RNN Vanish -> RNN Explode -> LSTM Highway!
	_demo_step = (_demo_step + 1) % 3
	if _demo_step == 0:
		_arch = ArchMode.RNN
		_w_h = 0.65
		_arch_opt.select(ArchMode.RNN)
		_wh_slider.set_value_no_signal(_w_h)
		_rnn_box.visible = true
		_lstm_box.visible = false
	elif _demo_step == 1:
		_arch = ArchMode.RNN
		_w_h = 1.65
		_arch_opt.select(ArchMode.RNN)
		_wh_slider.set_value_no_signal(_w_h)
		_rnn_box.visible = true
		_lstm_box.visible = false
	else:
		_arch = ArchMode.LSTM
		_f_gate = 0.96
		_arch_opt.select(ArchMode.LSTM)
		_fg_slider.set_value_no_signal(_f_gate)
		_rnn_box.visible = false
		_lstm_box.visible = true
	_recompute()
	_trigger_pulse(-1)


func reset_lab() -> void:
	_demo_step = 0
	_arch = ArchMode.RNN
	_seq_len = 8
	_w_h = 0.72
	_f_gate = 0.95
	_arch_opt.select(ArchMode.RNN)
	_len_slider.set_value_no_signal(_seq_len)
	_wh_slider.set_value_no_signal(_w_h)
	_fg_slider.set_value_no_signal(_f_gate)
	_rnn_box.visible = true
	_lstm_box.visible = false
	_recompute()
	_trigger_pulse(-1)


func _process(delta: float) -> void:
	if _auto_demo:
		_auto_timer += delta
		if _auto_timer >= 2.6:
			_auto_timer = 0.0
			step_forward()
	if _pulse_dir == 0:
		return
	_pulse_pos += float(_pulse_dir) * delta * 3.2
	if _pulse_dir > 0 and _pulse_pos >= float(_seq_len - 1):
		_pulse_pos = float(_seq_len - 1)
		_pulse_dir = 0
	elif _pulse_dir < 0 and _pulse_pos <= 0.0:
		_pulse_pos = 0.0
		_pulse_dir = 0
	_canvas.queue_redraw()


func _update_stats_and_formula() -> void:
	var g0 := float(_grad_vals[0])
	var mem_end := float(_cell_vals[_seq_len - 1]) if _arch == ArchMode.LSTM else float(_mem_vals[_seq_len - 1])
	var diag := ""
	if g0 < 0.05:
		diag = "[color=%s]诊断：严重梯度消失（t=1 几乎无法更新）[/color]" % Palette.HEX_CORAL
	elif g0 > 5.0:
		diag = "[color=%s]诊断：梯度爆炸（参数更新失控发散）[/color]" % Palette.HEX_GOLD
	else:
		diag = "[color=%s]诊断：梯度顺畅传回 t=1（记住长期上下文）[/color]" % Palette.HEX_EMERALD

	_stats_rtl.text = (
		"[color=%s]首步记忆留存 (t=%d):[/color] %.3f\n" +
		"[color=%s]传回 t=1 的梯度:[/color] %.4f\n%s"
	) % [
		Palette.HEX_CYAN, _seq_len, mem_end,
		Palette.HEX_GOLD, g0,
		diag
	]

	if _arch == ArchMode.RNN:
		emit_formula(
			"RNN 随时间反向传播 · BPTT",
			[
				{"key": "core", "text": "h_t = tanh(", "color": Palette.HEX_CYAN},
				{"key": "wh", "text": "W_h", "color": Palette.HEX_GOLD},
				{"key": "", "text": "·h_{t-1} + W_x·x_t)  |  ", "color": Palette.HEX_TEXT},
				{"key": "core", "text": "∂h_T/∂h_1", "color": Palette.HEX_CORAL},
				{"key": "", "text": " = Π ", "color": Palette.HEX_TEXT},
				{"key": "wh", "text": "W_h", "color": Palette.HEX_GOLD},
				{"key": "", "text": "·σ'(z_k)", "color": Palette.HEX_VIOLET}
			],
			"[color=%s]T=%d[/color]  [color=%s]W_h=%.2f[/color]  [color=%s]|∂h_T/∂h_1|=%.4f[/color]" % [
				Palette.HEX_VIOLET, _seq_len, Palette.HEX_GOLD, _w_h,
				Palette.HEX_CORAL if (g0 < 0.05 or g0 > 5.0) else Palette.HEX_EMERALD, g0
			],
			"梯度随时间步呈指数连乘：(W_h·σ')^(T-1) 极易衰减归零或爆炸。",
			"展示普通 RNN 反向传播时为何难以学习跨度超过 6~10 步的长期依赖。",
			"[b][color=#38BDF8]一、逐符号拆解[/color][/b]\n• [color=#38BDF8][b]h_t[/b][/color]：第 t 个时间步的隐状态（短期记忆载体）。\n• [color=#FBBF24][b]W_h[/b][/color]：所有时间步共享的循环权重矩阵。\n• [color=#A78BFA][b]σ'(z_k)[/b][/color]：tanh 激活导数，取值恒在 (0, 1] 之间。\n• [color=#FB7185][b]∂h_T/∂h_1[/b][/color]：末尾误差传回第 1 步的总梯度，等于 T-1 项局部导数连乘。\n\n[b][color=#FB7185]二、为何必然面临两难？[/color][/b]\n只要每步乘子略小于 1（如 0.65），连乘 8 次就只剩 0.03；若强行调大 W_h 超过 1，又会迅速爆炸。这正是 LSTM 与后来 Transformer 出现的核心原因。"
		)
	else:
		emit_formula(
			"LSTM 细胞状态高速公路 · Cell Highway",
			[
				{"key": "core", "text": "C_t", "color": Palette.HEX_EMERALD},
				{"key": "", "text": " = ", "color": Palette.HEX_TEXT},
				{"key": "fg", "text": "f_t", "color": Palette.HEX_GOLD},
				{"key": "", "text": " ⊙ C_{t-1} + ", "color": Palette.HEX_TEXT},
				{"key": "ig", "text": "i_t", "color": Palette.HEX_CYAN},
				{"key": "", "text": " ⊙ C̃_t   |   ∂C_T/∂C_1 ≈ Π ", "color": Palette.HEX_TEXT},
				{"key": "fg", "text": "f_k", "color": Palette.HEX_GOLD}
			],
			"[color=%s]T=%d[/color]  [color=%s]f_t=%.2f[/color]  [color=%s]i_t=%.2f[/color]  [color=%s]|∂C_T/∂C_1|=%.4f[/color]" % [
				Palette.HEX_VIOLET, _seq_len, Palette.HEX_GOLD, _f_gate,
				Palette.HEX_CYAN, _i_gate, Palette.HEX_EMERALD, g0
			],
			"LSTM 用加法更新替代连乘非线性压缩，遗忘门 f_t 接近 1 时梯度几乎无损通行。",
			"LSTM 核心创新：在传统隐状态之上架设一条只做逐元素缩放与加法的细胞高速通道。",
			"[b][color=#34D399]一、逐符号拆解[/color][/b]\n• [color=#34D399][b]C_t[/b][/color]：细胞状态（长期记忆高速公路），像传送带一样贯通整条序列。\n• [color=#FBBF24][b]f_t ∈ (0, 1)[/b][/color]（遗忘门）：决定从上一刻记忆 C_{t-1} 中保留多少比例。\n• [color=#38BDF8][b]i_t ∈ (0, 1)[/b][/color]（输入门）：决定把当前新信息 C̃_t 写入多少到高速公路上。\n• [b]⊙[/b]：逐元素相乘。\n\n[b][color=#FBBF24]二、数学魔力[/color][/b]\n因为 C_t 对 C_{t-1} 是线性加法关系（没有嵌套 tanh 和反复矩阵乘），只要遗忘门打开（f_t ≈ 0.95），第 1 步「过敏史」的信息与反向梯度都能平稳穿越整段长病历！"
		)


func _on_canvas_draw() -> void:
	var sz := _canvas.size
	if sz.x < 120.0 or sz.y < 120.0:
		return

	var pad_x := 56.0
	var usable_w := sz.x - pad_x * 2.0
	var step_x := usable_w / float(maxi(_seq_len - 1, 1))

	var top_div := sz.y * 0.56
	var y_cell := sz.y * 0.16
	var y_hidden := sz.y * 0.34 if _arch == ArchMode.LSTM else sz.y * 0.28
	var y_input := sz.y * 0.48

	# Section header
	var hdr_txt := "① Vanilla RNN 时间步展开（循环连乘）" if _arch == ArchMode.RNN else "① LSTM 时间步展开（上方翠绿细胞状态高速公路 C_t）"
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(16, 24), hdr_txt, HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.CYAN if _arch == ArchMode.RNN else Palette.EMERALD)

	# 1. LSTM Top Cell-State Highway C_t
	if _arch == ArchMode.LSTM:
		var hw_start := Vector2(pad_x, y_cell)
		var hw_end := Vector2(pad_x + usable_w, y_cell)
		Palette.draw_glow_line(_canvas, hw_start, hw_end, Palette.EMERALD, 3.6, 0.35)
		Palette.draw_text(_canvas, Palette.font_math, Vector2(10, y_cell + 4), "C_t", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.EMERALD)
		for t in range(_seq_len):
			var cx := pad_x + float(t) * step_x
			var cv := clampf(float(_cell_vals[t]), 0.0, 1.0)
			Palette.draw_glow_dot(_canvas, Vector2(cx, y_cell), 9.0, Palette.EMERALD.lerp(Color.WHITE, cv * 0.4), Color.WHITE)
			# Gate connector from hidden/input to highway
			_canvas.draw_line(Vector2(cx, y_hidden - 18.0), Vector2(cx, y_cell + 10.0), Color(Palette.CYAN.r, Palette.CYAN.g, Palette.CYAN.b, 0.55), 1.5)
			if t < _seq_len - 1:
				var mx := cx + step_x * 0.5
				Palette.draw_text(_canvas, Palette.font_math, Vector2(mx - 14, y_cell - 12), "×%.2f" % _f_gate, HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.GOLD)

	# 2. Hidden state chain h_1 .. h_T
	Palette.draw_text(_canvas, Palette.font_math, Vector2(10, y_hidden + 4), "h_t", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.CYAN)
	for t in range(_seq_len):
		var cx := pad_x + float(t) * step_x
		var p_h := Vector2(cx, y_hidden)
		var p_in := Vector2(cx, y_input)

		# Connection to next timestep
		if t < _seq_len - 1:
			var p_next := Vector2(cx + step_x, y_hidden)
			var g_here := float(_grad_vals[t])
			var line_col := Palette.CYAN if _arch == ArchMode.RNN else Color(0.28, 0.45, 0.68, 0.65)
			if _pulse_dir < 0 and _arch == ArchMode.RNN:
				line_col = Palette.GOLD if g_here < 5.0 else Palette.CORAL
			Palette.draw_glow_arrow(_canvas, p_h + Vector2(20, 0), p_next - Vector2(20, 0), line_col, 2.0, 8.0)

		# Input arrow
		_canvas.draw_line(p_in - Vector2(0, 14), p_h + Vector2(0, 20), Color(Palette.TEXT_MUTED.r, Palette.TEXT_MUTED.g, Palette.TEXT_MUTED.b, 0.5), 1.4)

		# Hidden node circle
		var mv := clampf(absf(float(_mem_vals[t])), 0.0, 1.0)
		var fill := Color(0.08, 0.11, 0.19, 1.0).lerp(Color(0.14, 0.48, 0.68, 1.0), mv)
		var ring := Palette.CYAN if t == 0 else (Palette.GOLD if t == _seq_len - 1 else Palette.AXIS_COLOR)
		_canvas.draw_circle(p_h, 19.0, fill)
		_canvas.draw_arc(p_h, 19.0, 0.0, TAU, 28, ring, 2.0, true)
		Palette.draw_text(_canvas, Palette.font_math, p_h + Vector2(-14, 4), "%.2f" % float(_mem_vals[t]), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color.WHITE)

		# Token badge below
		var tok_txt: String = SAMPLE_TOKENS[0] if t == 0 else (SAMPLE_TOKENS[SAMPLE_TOKENS.size() - 1] if t == _seq_len - 1 else SAMPLE_TOKENS[1 + (t % (SAMPLE_TOKENS.size() - 2))])
		var tcol := Palette.CYAN if t == 0 else (Palette.GOLD if t == _seq_len - 1 else Palette.TEXT_MUTED)
		Palette.draw_text(_canvas, Palette.font_bold if (t == 0 or t == _seq_len - 1) else Palette.font_ui, Vector2(cx - 18, y_input + 2), tok_txt, HORIZONTAL_ALIGNMENT_LEFT, -1, 12, tcol)
		Palette.draw_text(_canvas, Palette.font_math, Vector2(cx - 10, y_input + 17), "t=%d" % (t + 1), HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.TEXT_DIM)

	# Animated pulse dot traveling along highway or hidden chain
	if _pulse_dir != 0:
		var px := pad_x + _pulse_pos * step_x
		var py := y_cell if _arch == ArchMode.LSTM else y_hidden
		var pcol := Palette.CYAN if _pulse_dir > 0 else Palette.GOLD
		Palette.draw_glow_dot(_canvas, Vector2(px, py), 7.5, pcol, Color.WHITE)

	# Divider
	_canvas.draw_line(Vector2(16, top_div), Vector2(sz.x - 16, top_div), Palette.PANEL_BORDER, 1.2)

	# 3. Bottom Zone: BPTT Gradient Magnitude Bar Chart
	var bar_top := top_div + 34.0
	var bar_bot := sz.y - 28.0
	var bar_h := maxf(bar_bot - bar_top, 40.0)
	var chart_title := "② 反向传播梯度强度  |∂h_T / ∂h_t|" if _arch == ArchMode.RNN else "② 细胞高速公路反向梯度强度  |∂C_T / ∂C_t|"
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(16, top_div + 20), chart_title, HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.GOLD)

	# Baseline & reference 1.0 line
	_canvas.draw_line(Vector2(pad_x - 20, bar_bot), Vector2(sz.x - pad_x + 20, bar_bot), Palette.AXIS_COLOR, 1.2)
	var ref_max := 2.0
	for gv in _grad_vals:
		ref_max = maxf(ref_max, minf(float(gv), 12.0))
	var y_one := bar_bot - (1.0 / ref_max) * bar_h
	_canvas.draw_line(Vector2(pad_x - 20, y_one), Vector2(sz.x - pad_x + 20, y_one), Color(Palette.EMERALD.r, Palette.EMERALD.g, Palette.EMERALD.b, 0.35), 1.0)
	Palette.draw_text(_canvas, Palette.font_math, Vector2(12, y_one + 4), "1.0", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.EMERALD)

	var bw := clampf(step_x * 0.46, 18.0, 44.0)
	for t in range(_seq_len):
		var cx := pad_x + float(t) * step_x
		var gv := float(_grad_vals[t])
		var h_px := clampf((minf(gv, ref_max) / ref_max) * bar_h, 2.0, bar_h)
		var col := Palette.EMERALD
		if gv < 0.08:
			col = Palette.CORAL
		elif gv > 3.5:
			col = Palette.GOLD
		var r := Rect2(Vector2(cx - bw * 0.5, bar_bot - h_px), Vector2(bw, h_px))
		_canvas.draw_rect(r, Color(col.r, col.g, col.b, 0.32), true)
		_canvas.draw_rect(r, col, false, 1.8)
		var vtxt := ("%.3f" % gv) if gv < 1.0 else ("%.1f" % gv)
		Palette.draw_text(_canvas, Palette.font_math, Vector2(cx - 16, bar_bot - h_px - 6), vtxt, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, col)
		Palette.draw_text(_canvas, Palette.font_math, Vector2(cx - 10, bar_bot + 15), "t=%d" % (t + 1), HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.TEXT_DIM)
