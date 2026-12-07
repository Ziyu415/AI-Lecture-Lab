extends LabBase
## Lab 2.4: Generative Adversarial Network (GAN) — Live Alternating G vs D Minimax Game.
## Real 1D Generator (1->8->1) and Discriminator (1->10->1) trained live with Adam.
## Visualizes P_data(x), KDE of P_G(x), Discriminator curve D(x), gradient push arrows,
## Nash equilibrium D(x) = 0.5, and toggleable adversarial metrics chart.

const X_MIN := -4.2
const X_MAX := 4.2
const PLOT_N := 120
const G_H := 8
const D_H := 10
const BATCH := 48

var _canvas: Control
var _chart_canvas: Control
var _chart_panel: PanelContainer

var _preset_opt: OptionButton
var _k_slider: HSlider
var _k_lbl: Label
var _lr_slider: HSlider
var _lr_lbl: Label
var _speed_slider: HSlider
var _speed_lbl: Label
var _play_btn: Button
var _chk_arrows: CheckButton
var _chk_chart: CheckButton
var _stats_rtl: RichTextLabel

var _preset_idx: int = 0
var _d_steps_per_g: int = 2
var _lr: float = 0.022
var _steps_per_sec: float = 6.0
var _play_accum: float = 0.0
var _show_arrows: bool = true
var _playing: bool = false
var _step_count: int = 0

# Generator parameters: 1 -> G_H (tanh) -> 1 (linear)
var _gw1 := PackedFloat64Array()
var _gb1 := PackedFloat64Array()
var _gw2 := PackedFloat64Array()
var _gb2: float = 0.0

# Discriminator parameters: 1 -> D_H (tanh) -> 1 (sigmoid)
var _dw1 := PackedFloat64Array()
var _db1 := PackedFloat64Array()
var _dw2 := PackedFloat64Array()
var _db2: float = 0.0

var _adam_m: Dictionary = {}
var _adam_v: Dictionary = {}
var _adam_t_d: int = 0
var _adam_t_g: int = 0

# Fixed visualization z batch & live history
var _vis_z := PackedFloat64Array()
var _fake_samples := PackedFloat64Array()
var _d_real_avg: float = 0.5
var _d_fake_avg: float = 0.5
var _hist_d_real: Array[float] = []
var _hist_d_fake: Array[float] = []

var _rng := RandomNumberGenerator.new()


func get_lab_id() -> String:
	return "lab_09"


func get_lab_title() -> String:
	return "2.4 生成对抗网络 GAN"


func _ready() -> void:
	_vis_z.resize(96)
	_fake_samples.resize(96)
	_rng.seed = 404
	for i in range(96):
		_vis_z[i] = clampf(_rng.randfn(0.0, 1.0), -2.6, 2.6)
	_build_ui()
	_reset_networks()


func _build_ui() -> void:
	var hbox := HBoxContainer.new()
	hbox.set_anchors_preset(Control.PRESET_FULL_RECT)
	hbox.add_theme_constant_override("separation", 10)
	add_child(hbox)

	# --- Left Column: Main GAN Arena + Toggleable D(real)/D(fake) Convergence Chart ---
	var left_vb := VBoxContainer.new()
	left_vb.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	left_vb.size_flags_vertical = Control.SIZE_EXPAND_FILL
	left_vb.add_theme_constant_override("separation", 8)
	hbox.add_child(left_vb)

	var arena_panel := PanelContainer.new()
	arena_panel.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	arena_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	arena_panel.size_flags_stretch_ratio = 1.7
	arena_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.048, 0.066, 0.112, 0.92), Palette.PANEL_BORDER, 10, 1
	))
	left_vb.add_child(arena_panel)

	var wrap := Control.new()
	wrap.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	wrap.size_flags_vertical = Control.SIZE_EXPAND_FILL
	arena_panel.add_child(wrap)

	_canvas = Control.new()
	_canvas.set_anchors_preset(Control.PRESET_FULL_RECT)
	_canvas.clip_contents = true
	_canvas.draw.connect(_on_canvas_draw)
	wrap.add_child(_canvas)

	var a_help := HelpBadge.new(
		"如何看懂 GAN 对抗博弈图",
		"绿线为真实分布 P_data，青线为生成分布 P_G，金线为判别器打分 D(x) ∈ [0, 1]。",
		"[b][color=#38BDF8]三条曲线一台戏[/color][/b]\n• [color=#34D399][b]翠绿曲线 P_data(x)[/b][/color]：真实数据分布（目标）。\n• [color=#38BDF8][b]青色曲线 P_G(x)[/b][/color]：生成器把随机噪声 z 映射出的假样本分布。\n• [color=#FBBF24][b]金色曲线 D(x)[/b][/color]：判别器认为位置 x 像“真数据”的概率（右侧坐标 0~1）。\n• [color=#FB7185][b]珊瑚色箭头[/b][/color]：D(x) 给生成器提供的梯度推力方向——哪边 D(x) 更高，生成器就把假样本往哪边推！\n\n当青线完全盖住绿线时，判别器只能瞎猜，金线会压平在 [b]0.5 虚线（纳什均衡）[/b]！"
	)
	a_help.anchor_left = 1.0
	a_help.anchor_right = 1.0
	a_help.offset_left = -28
	a_help.offset_right = -6
	a_help.offset_top = 6
	a_help.offset_bottom = 28
	wrap.add_child(a_help)

	# Bottom adversarial metrics panel
	_chart_panel = PanelContainer.new()
	_chart_panel.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_chart_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_chart_panel.size_flags_stretch_ratio = 0.65
	_chart_panel.custom_minimum_size = Vector2(0, 118)
	_chart_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.045, 0.064, 0.108, 0.94), Palette.PANEL_BORDER, 10, 1
	))
	left_vb.add_child(_chart_panel)

	var cvb := VBoxContainer.new()
	cvb.add_theme_constant_override("separation", 3)
	_chart_panel.add_child(cvb)

	cvb.add_child(Palette.make_section_header(
		"判别器置信度曲线  D(x_real) vs D(G(z))", Palette.GOLD,
		"为什么 GAN 的目标不是 Loss 归零？",
		"不同于监督学习，GAN 理想收敛时 D(x_real) 与 D(G(z)) 都会汇聚到 0.5！",
		"如果 D(x_real)→1 且 D(G(z))→0，说明判别器太强、把生成器彻底碾压（此时梯度消失，生成器学不动）。\n理想博弈下，两者会交替拉锯并最终双双逼近虚线 [b]0.5（抛硬币水平）[/b]。"
	))

	_chart_canvas = Control.new()
	_chart_canvas.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_chart_canvas.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_chart_canvas.clip_contents = true
	_chart_canvas.draw.connect(_on_chart_draw)
	cvb.add_child(_chart_canvas)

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
		"真实分布 P_data", Palette.EMERALD,
		"单峰收敛 vs 双峰模态坍缩",
		"单峰场景适合清晰演示纳什均衡；双峰场景可直观观察 GAN 经典的模态坍缩。",
		"• [b]① 单峰分布[/b]：生成器从左侧起步，在判别器斜率推动下稳步滑入右侧真峰并抵达 D(x)≈0.5。\n• [b]② 双峰分布[/b]：由于生成器只需骗过判别器，常常只锁死其中一座峰而完全忽略另一座（Mode Collapse），这也是后来扩散模型兴起的重要原因之一。"
	))

	_preset_opt = Palette.make_option_button()
	_preset_opt.add_item("① 单峰分布", 0)
	_preset_opt.add_item("② 双峰分布", 1)
	_preset_opt.select(0)
	_preset_opt.item_selected.connect(func(idx: int) -> void:
		_preset_idx = idx
		_reset_networks()
	)
	svb.add_child(_preset_opt)

	svb.add_child(HSeparator.new())
	svb.add_child(Palette.make_section_header(
		"交替博弈控制", Palette.GOLD,
		"为什么要交替训练 D 和 G？",
		"先训 k 步 D 磨利“火眼金睛”，再训 1 步 G 沿着 D 的斜率偷师进化。",
		"• 只训 D（冻结 G）：金线 D(x) 在真峰处升高、假峰处压低，形成陡峭斜坡。\n• 只训 G（冻结 D）：青色假分布顺着金线斜坡向右滑动。\n• 开启自动博弈：两者交替迭代，互相促进。"
	))

	var man_row := HBoxContainer.new()
	man_row.add_theme_constant_override("separation", 6)
	svb.add_child(man_row)

	var b_d := Button.new()
	b_d.text = "只训判别器 D"
	b_d.focus_mode = Control.FOCUS_NONE
	b_d.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	b_d.pressed.connect(func() -> void:
		_train_d_step()
		_train_d_step()
		_refresh_visuals()
		pulse_symbol("D", 0.75)
	)
	man_row.add_child(b_d)

	var b_g := Button.new()
	b_g.text = "只训生成器 G"
	b_g.focus_mode = Control.FOCUS_NONE
	b_g.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	b_g.pressed.connect(func() -> void:
		_train_g_step()
		_train_g_step()
		_refresh_visuals()
		pulse_symbol("G", 0.75)
	)
	man_row.add_child(b_g)

	_play_btn = Button.new()
	_play_btn.text = "▶ 自动对抗博弈"
	_play_btn.toggle_mode = true
	_play_btn.focus_mode = Control.FOCUS_NONE
	_play_btn.toggled.connect(func(v: bool) -> void:
		_playing = v
		_play_accum = 0.0
		_play_btn.text = "⏸ 暂停博弈" if v else "▶ 自动对抗博弈"
	)
	svb.add_child(_play_btn)

	var spd_hdr := Palette.make_param_header("演示速度", Palette.VIOLET)
	svb.add_child(spd_hdr["row"])
	_speed_lbl = spd_hdr["value_label"]
	_speed_lbl.text = "%d 步/秒" % int(_steps_per_sec)

	_speed_slider = HSlider.new()
	_speed_slider.min_value = 2.0
	_speed_slider.max_value = 24.0
	_speed_slider.step = 1.0
	_speed_slider.value = _steps_per_sec
	_speed_slider.value_changed.connect(func(v: float) -> void:
		_steps_per_sec = v
		_speed_lbl.text = "%d 步/秒" % int(v)
	)
	svb.add_child(_speed_slider)

	var k_hdr := Palette.make_param_header("每轮 D/G 步数比 k", Palette.GOLD)
	svb.add_child(k_hdr["row"])
	_k_lbl = k_hdr["value_label"]
	_k_lbl.text = "k = %d" % _d_steps_per_g

	_k_slider = HSlider.new()
	_k_slider.min_value = 1
	_k_slider.max_value = 5
	_k_slider.step = 1
	_k_slider.value = _d_steps_per_g
	_k_slider.value_changed.connect(func(v: float) -> void:
		_d_steps_per_g = int(v)
		_k_lbl.text = "k = %d" % _d_steps_per_g
	)
	svb.add_child(_k_slider)

	var lr_hdr := Palette.make_param_header("学习率 η", Palette.CYAN)
	svb.add_child(lr_hdr["row"])
	_lr_lbl = lr_hdr["value_label"]
	_lr_lbl.text = "%.3f" % _lr

	_lr_slider = HSlider.new()
	_lr_slider.min_value = 0.01
	_lr_slider.max_value = 0.08
	_lr_slider.step = 0.005
	_lr_slider.value = _lr
	_lr_slider.value_changed.connect(func(v: float) -> void:
		_lr = v
		_lr_lbl.text = "%.3f" % _lr
	)
	svb.add_child(_lr_slider)

	var t_arr := Palette.make_toggle_with_help(
		"显示生成器梯度推力", true,
		"判别器斜率引导生成器",
		"珊瑚色箭头指向 ∂D(x)/∂x > 0 的方向，直观展示 D 如何把假样本推向真峰。",
		"生成器自己从未见过哪怕一个真实样本！它完全依赖判别器 D(x) 曲线的局部斜率：哪边 D 更高，就往哪边调整输出。"
	)
	_chk_arrows = t_arr["check"]
	_chk_arrows.toggled.connect(func(v: bool) -> void:
		_show_arrows = v
		_canvas.queue_redraw()
	)
	svb.add_child(t_arr["row"])

	var t_ch := Palette.make_toggle_with_help(
		"显示置信度曲线", true,
		"D(x_real) 与 D(G(z)) 监控",
		"展开/收起底部判别器置信度随迭代步数的变化曲线。",
		"当两条曲线在 0.5 附近交汇时，说明生成器已成功骗过判别器，博弈接近纳什均衡。"
	)
	_chk_chart = t_ch["check"]
	_chk_chart.toggled.connect(func(v: bool) -> void:
		_chart_panel.visible = v
	)
	svb.add_child(t_ch["row"])

	svb.add_child(HSeparator.new())
	_stats_rtl = RichTextLabel.new()
	_stats_rtl.bbcode_enabled = true
	_stats_rtl.fit_content = true
	_stats_rtl.scroll_active = false
	_stats_rtl.add_theme_font_override("normal_font", Palette.font_math)
	_stats_rtl.add_theme_font_size_override("normal_font_size", 12)
	svb.add_child(_stats_rtl)


func _reset_networks() -> void:
	_playing = false
	if _play_btn != null:
		_play_btn.set_pressed_no_signal(false)
		_play_btn.text = "▶ 自动对抗博弈"
	_step_count = 0
	_adam_m.clear()
	_adam_v.clear()
	_adam_t_d = 0
	_adam_t_g = 0
	_hist_d_real.clear()
	_hist_d_fake.clear()

	_rng.seed = 2026 + _preset_idx * 17
	_gw1.resize(G_H)
	_gb1.resize(G_H)
	_gw2.resize(G_H)
	for j in range(G_H):
		_gw1[j] = _rng.randfn(0.0, 0.55)
		_gb1[j] = _rng.randfn(0.0, 0.25)
		_gw2[j] = _rng.randfn(0.0, 0.35)
	# Start generator displaced to the left so its migration across x is super dramatic!
	_gb2 = -1.75 if _preset_idx == 0 else -0.20

	_dw1.resize(D_H)
	_db1.resize(D_H)
	_dw2.resize(D_H)
	for j in range(D_H):
		_dw1[j] = _rng.randfn(0.0, 0.75)
		_db1[j] = _rng.randfn(0.0, 0.35)
		_dw2[j] = _rng.randfn(0.0, 0.45)
	_db2 = 0.0

	# Warm up D slightly for 3 steps so initial D(x) slope is immediately visible!
	for _i in range(3):
		_train_d_step()
	_refresh_visuals()


func reset_lab() -> void:
	_reset_networks()


func step_forward() -> void:
	for _k in range(_d_steps_per_g):
		_train_d_step()
	_train_g_step()
	_step_count += 1
	_refresh_visuals()
	pulse_symbol("G", 0.5)
	pulse_symbol("D", 0.5)


func _process(delta: float) -> void:
	if not _playing:
		return
	_play_accum += delta
	var interval := 1.0 / maxf(_steps_per_sec, 1.0)
	if _play_accum >= interval:
		_play_accum -= interval
		step_forward()
		if _step_count >= 260:
			_playing = false
			_play_btn.set_pressed_no_signal(false)
			_play_btn.text = "▶ 自动对抗博弈"


func _sigmoid(x: float) -> float:
	return 1.0 / (1.0 + exp(-clampf(x, -18.0, 18.0)))


func _sample_real() -> float:
	if _preset_idx == 0:
		return clampf(_rng.randfn(1.55, 0.52), X_MIN + 0.2, X_MAX - 0.2)
	else:
		var mode := -1.85 if _rng.randf() < 0.5 else 1.85
		return clampf(_rng.randfn(mode, 0.45), X_MIN + 0.2, X_MAX - 0.2)


func _eval_p_data(x: float) -> float:
	if _preset_idx == 0:
		var z := (x - 1.55) / 0.52
		return exp(-0.5 * z * z) / (0.52 * sqrt(TAU))
	else:
		var z1 := (x + 1.85) / 0.45
		var z2 := (x - 1.85) / 0.45
		return 0.5 * (exp(-0.5 * z1 * z1) + exp(-0.5 * z2 * z2)) / (0.45 * sqrt(TAU))


func _g_forward(z: float) -> Dictionary:
	var h := PackedFloat64Array()
	h.resize(G_H)
	var out := _gb2
	for j in range(G_H):
		var hj := tanh(float(_gw1[j]) * z + float(_gb1[j]))
		h[j] = hj
		out += float(_gw2[j]) * hj
	return {"h": h, "x": clampf(out, X_MIN + 0.1, X_MAX - 0.1)}


func _d_forward(x: float) -> Dictionary:
	var h := PackedFloat64Array()
	h.resize(D_H)
	var logit := _db2
	for j in range(D_H):
		var hj := tanh(float(_dw1[j]) * x + float(_db1[j]))
		h[j] = hj
		logit += float(_dw2[j]) * hj
	return {"h": h, "p": _sigmoid(logit)}


func _adam(key: String, val: float, grad: float, t: int, lr: float) -> float:
	var m := 0.85 * float(_adam_m.get(key, 0.0)) + 0.15 * grad
	var v := 0.99 * float(_adam_v.get(key, 0.0)) + 0.01 * grad * grad
	_adam_m[key] = m
	_adam_v[key] = v
	var mh := m / (1.0 - pow(0.85, float(t)))
	var vh := v / (1.0 - pow(0.99, float(t)))
	return val - lr * mh / (sqrt(vh) + 1e-8)


func _train_d_step() -> void:
	_adam_t_d += 1
	var gdw1 := PackedFloat64Array()
	var gdb1 := PackedFloat64Array()
	var gdw2 := PackedFloat64Array()
	gdw1.resize(D_H)
	gdb1.resize(D_H)
	gdw2.resize(D_H)
	var gdb2 := 0.0
	var inv_b := 1.0 / float(BATCH)

	for _i in range(BATCH):
		# Real sample (label = 1): d(-log D(x))/dlogit = (D(x) - 1)
		var xr := _sample_real()
		var dr := _d_forward(xr)
		var d_logit_r := (float(dr["p"]) - 1.0) * inv_b
		var hr: PackedFloat64Array = dr["h"]
		gdb2 += d_logit_r
		for j in range(D_H):
			var hj := float(hr[j])
			gdw2[j] += d_logit_r * hj
			var dz := d_logit_r * float(_dw2[j]) * (1.0 - hj * hj)
			gdw1[j] += dz * xr
			gdb1[j] += dz

		# Fake sample (label = 0): d(-log(1 - D(xf)))/dlogit = D(xf)
		var z := clampf(_rng.randfn(0.0, 1.0), -2.6, 2.6)
		var xf := float(_g_forward(z)["x"])
		var df := _d_forward(xf)
		var d_logit_f := float(df["p"]) * inv_b
		var hf: PackedFloat64Array = df["h"]
		gdb2 += d_logit_f
		for j in range(D_H):
			var hj := float(hf[j])
			gdw2[j] += d_logit_f * hj
			var dz := d_logit_f * float(_dw2[j]) * (1.0 - hj * hj)
			gdw1[j] += dz * xf
			gdb1[j] += dz

	for j in range(D_H):
		_dw1[j] = _adam("dw1_%d" % j, float(_dw1[j]), float(gdw1[j]), _adam_t_d, _lr)
		_db1[j] = _adam("db1_%d" % j, float(_db1[j]), float(gdb1[j]), _adam_t_d, _lr)
		_dw2[j] = _adam("dw2_%d" % j, float(_dw2[j]), float(gdw2[j]), _adam_t_d, _lr)
	_db2 = _adam("db2", _db2, gdb2, _adam_t_d, _lr)


func _train_g_step() -> void:
	_adam_t_g += 1
	var ggw1 := PackedFloat64Array()
	var ggb1 := PackedFloat64Array()
	var ggw2 := PackedFloat64Array()
	ggw1.resize(G_H)
	ggb1.resize(G_H)
	ggw2.resize(G_H)
	var ggb2 := 0.0
	var inv_b := 1.0 / float(BATCH)

	for _i in range(BATCH):
		var z := clampf(_rng.randfn(0.0, 1.0), -2.6, 2.6)
		var gf := _g_forward(z)
		var xf := float(gf["x"])
		var gh: PackedFloat64Array = gf["h"]
		var df := _d_forward(xf)
		var dh: PackedFloat64Array = df["h"]
		# Non-saturating loss L_G = -log D(G(z)) => dL_G/dlogit = (D(xf) - 1)
		var d_logit := (float(df["p"]) - 1.0) * inv_b
		# Backprop through D to get dL_G / d(xf)
		var d_xf := 0.0
		for j in range(D_H):
			var hj := float(dh[j])
			d_xf += d_logit * float(_dw2[j]) * (1.0 - hj * hj) * float(_dw1[j])

		# Backprop d_xf into G
		ggb2 += d_xf
		for j in range(G_H):
			var hj := float(gh[j])
			ggw2[j] += d_xf * hj
			var dz := d_xf * float(_gw2[j]) * (1.0 - hj * hj)
			ggw1[j] += dz * z
			ggb1[j] += dz

	for j in range(G_H):
		_gw1[j] = _adam("gw1_%d" % j, float(_gw1[j]), float(ggw1[j]), _adam_t_g, _lr * 0.9)
		_gb1[j] = _adam("gb1_%d" % j, float(_gb1[j]), float(ggb1[j]), _adam_t_g, _lr * 0.9)
		_gw2[j] = _adam("gw2_%d" % j, float(_gw2[j]), float(ggw2[j]), _adam_t_g, _lr * 0.9)
	_gb2 = _adam("gb2", _gb2, ggb2, _adam_t_g, _lr * 0.9)


func _refresh_visuals() -> void:
	var sum_df := 0.0
	for i in range(_vis_z.size()):
		var xf := float(_g_forward(float(_vis_z[i]))["x"])
		_fake_samples[i] = xf
		sum_df += float(_d_forward(xf)["p"])
	_d_fake_avg = sum_df / float(_vis_z.size())

	var sum_dr := 0.0
	for _i in range(48):
		sum_dr += float(_d_forward(_sample_real())["p"])
	_d_real_avg = sum_dr / 48.0

	_hist_d_real.append(_d_real_avg)
	_hist_d_fake.append(_d_fake_avg)
	if _hist_d_real.size() > 120:
		_hist_d_real.remove_at(0)
		_hist_d_fake.remove_at(0)

	var eq_gap := absf(_d_real_avg - 0.5) + absf(_d_fake_avg - 0.5)
	var eq_msg := "[color=%s]状态：接近纳什均衡 D≈0.5！[/color]" % Palette.HEX_EMERALD if eq_gap < 0.16 else "[color=%s]状态：对抗博弈进行中…[/color]" % Palette.HEX_GOLD

	_stats_rtl.text = (
		"[color=%s]博弈轮数:[/color] %d\n" +
		"[color=%s]D(x_real):[/color] %.3f\n" +
		"[color=%s]D(G(z)):[/color] %.3f\n%s"
	) % [
		Palette.HEX_TEXT, _step_count,
		Palette.HEX_EMERALD, _d_real_avg,
		Palette.HEX_CYAN, _d_fake_avg,
		eq_msg
	]

	emit_formula(
		"GAN 极小极大博弈 · Minimax Game",
		[
			{"key": "G", "text": "min_G ", "color": Palette.HEX_CYAN},
			{"key": "D", "text": "max_D ", "color": Palette.HEX_GOLD},
			{"key": "", "text": "V(D,G) = E[log ", "color": Palette.HEX_TEXT},
			{"key": "D", "text": "D(x)", "color": Palette.HEX_GOLD},
			{"key": "", "text": "] + E[log(1 - ", "color": Palette.HEX_TEXT},
			{"key": "D", "text": "D(", "color": Palette.HEX_GOLD},
			{"key": "G", "text": "G(z)", "color": Palette.HEX_CYAN},
			{"key": "D", "text": ")", "color": Palette.HEX_GOLD},
			{"key": "", "text": ")]", "color": Palette.HEX_TEXT}
		],
		"[color=%s]Step=%d[/color]  [color=%s]D(x_real)=%.3f[/color]  [color=%s]D(G(z))=%.3f[/color]  [color=%s]Nash=0.500[/color]" % [
			Palette.HEX_TEXT, _step_count, Palette.HEX_EMERALD, _d_real_avg,
			Palette.HEX_CYAN, _d_fake_avg, Palette.HEX_GOLD
		],
		"判别器推高真/假分数差，生成器顺着 D(x) 斜坡挪动，直到假乱真且 D(x)≡0.5。",
		"两个神经网络的零和博弈目标：最优解等价于最小化真实分布与生成分布的 JS 散度。",
		"[b][color=#38BDF8]一、逐符号拆解[/color][/b]\n• [color=#FBBF24][b]D(x) ∈ (0, 1)[/b][/color]（判别器）：判断样本 x 来自真实数据的概率，目标让 D(x_real)→1 且 D(G(z))→0。\n• [color=#38BDF8][b]G(z)[/b][/color]（生成器）：输入高斯噪声 z ~ N(0, 1)，输出假样本，目标让 D(G(z))→1 骗过判别器。\n• [b]max_D / min_G[/b]：先固定 G 放大目标训练 D，再固定 D 缩小目标训练 G。\n\n[b][color=#34D399]二、衔接 1.5 散度理论[/color][/b]\n当 D 达到最优时，生成器的目标恰好等价于最小化 [b]D_JS(P_data ‖ P_G)[/b]；全局唯一纳什均衡点满足 P_G = P_data 且 D(x) ≡ 0.5。"
	)

	_canvas.queue_redraw()
	_chart_canvas.queue_redraw()


func _eval_kde_fake(x: float) -> float:
	var bw := 0.34
	var s := 0.0
	for i in range(_fake_samples.size()):
		var u := (x - float(_fake_samples[i])) / bw
		s += exp(-0.5 * u * u)
	return s / (float(_fake_samples.size()) * bw * sqrt(TAU))


func _on_canvas_draw() -> void:
	var sz := _canvas.size
	if sz.x < 80.0 or sz.y < 80.0:
		return
	var pad_l := 40.0
	var pad_r := 40.0
	var pad_t := 38.0
	var pad_b := 34.0
	var w := sz.x - pad_l - pad_r
	var h := sz.y - pad_t - pad_b

	var x_to_px := func(xv: float) -> float:
		return pad_l + (xv - X_MIN) / (X_MAX - X_MIN) * w
	var y_prob_to_px := func(yv: float) -> float:
		return pad_t + (1.0 - clampf(yv, 0.0, 1.05) / 1.05) * h

	# Baseline & grid
	_canvas.draw_line(Vector2(pad_l, pad_t + h), Vector2(pad_l + w, pad_t + h), Palette.AXIS_COLOR, 1.4)
	_canvas.draw_line(Vector2(pad_l, pad_t), Vector2(pad_l, pad_t + h), Palette.AXIS_COLOR, 1.2)
	_canvas.draw_line(Vector2(pad_l + w, pad_t), Vector2(pad_l + w, pad_t + h), Color(Palette.GOLD.r, Palette.GOLD.g, Palette.GOLD.b, 0.45), 1.2)

	# Nash equilibrium dashed line D(x) = 0.5
	var y_half: float = y_prob_to_px.call(0.5)
	for seg in range(0, 44, 2):
		var sx0 := pad_l + float(seg) / 44.0 * w
		var sx1 := pad_l + float(seg + 1) / 44.0 * w
		_canvas.draw_line(Vector2(sx0, y_half), Vector2(sx1, y_half), Color(Palette.GOLD.r, Palette.GOLD.g, Palette.GOLD.b, 0.42), 1.2)
	Palette.draw_text(_canvas, Palette.font_math, Vector2(pad_l + w + 4, y_half + 4), "0.5", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD)
	Palette.draw_text(_canvas, Palette.font_math, Vector2(pad_l + w + 4, pad_t + 10), "1.0", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD)

	# Curves: P_data (emerald), P_G KDE (cyan), Discriminator D(x) (gold)
	var real_pts := PackedVector2Array()
	var fake_pts := PackedVector2Array()
	var d_pts := PackedVector2Array()
	var real_poly := PackedVector2Array([Vector2(pad_l, pad_t + h)])
	var fake_poly := PackedVector2Array([Vector2(pad_l, pad_t + h)])

	for i in range(PLOT_N):
		var xv := lerpf(X_MIN, X_MAX, float(i) / float(PLOT_N - 1))
		var px: float = x_to_px.call(xv)
		var py_r: float = y_prob_to_px.call(_eval_p_data(xv) * 0.95)
		var py_f: float = y_prob_to_px.call(_eval_kde_fake(xv) * 0.95)
		var py_d: float = y_prob_to_px.call(float(_d_forward(xv)["p"]))
		real_pts.append(Vector2(px, py_r))
		fake_pts.append(Vector2(px, py_f))
		d_pts.append(Vector2(px, py_d))
		real_poly.append(Vector2(px, py_r))
		fake_poly.append(Vector2(px, py_f))

	real_poly.append(Vector2(pad_l + w, pad_t + h))
	fake_poly.append(Vector2(pad_l + w, pad_t + h))

	_canvas.draw_colored_polygon(real_poly, Color(Palette.EMERALD.r, Palette.EMERALD.g, Palette.EMERALD.b, 0.14))
	_canvas.draw_colored_polygon(fake_poly, Color(Palette.CYAN.r, Palette.CYAN.g, Palette.CYAN.b, 0.16))
	Palette.draw_glow_polyline(_canvas, real_pts, Palette.EMERALD, 2.8, 0.25)
	Palette.draw_glow_polyline(_canvas, fake_pts, Palette.CYAN, 2.8, 0.30)
	Palette.draw_glow_polyline(_canvas, d_pts, Palette.GOLD, 2.4, 0.28)

	# Fake sample ticks along bottom axis + gradient push arrows
	for i in range(0, _fake_samples.size(), 3):
		var xf := float(_fake_samples[i])
		var px: float = x_to_px.call(xf)
		_canvas.draw_circle(Vector2(px, pad_t + h - 4.0), 3.0, Color(Palette.CYAN.r, Palette.CYAN.g, Palette.CYAN.b, 0.80))

	if _show_arrows:
		for i in range(0, _fake_samples.size(), 12):
			var xf := float(_fake_samples[i])
			var d_plus := float(_d_forward(xf + 0.08)["p"])
			var d_minus := float(_d_forward(xf - 0.08)["p"])
			var slope := (d_plus - d_minus) / 0.16
			if absf(slope) > 0.04:
				var px: float = x_to_px.call(xf)
				var py: float = y_prob_to_px.call(_eval_kde_fake(xf) * 0.95)
				var dx_px := clampf(slope * 42.0, -34.0, 34.0)
				Palette.draw_glow_arrow(_canvas, Vector2(px, py), Vector2(px + dx_px, py), Palette.CORAL, 1.8, 7.0)

	# Top legend
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(46, 22), "━ 真实分布 P_data", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.EMERALD)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(182, 22), "━ 生成分布 P_G", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CYAN)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(304, 22), "━ 判别器 D(x)", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.GOLD)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(422, 22), "→ 梯度推力", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CORAL)


func _on_chart_draw() -> void:
	var sz := _chart_canvas.size
	if sz.x < 60.0 or sz.y < 30.0:
		return
	var pad_l := 36.0
	var pad_r := 14.0
	var pad_t := 8.0
	var pad_b := 16.0
	var w := sz.x - pad_l - pad_r
	var h := sz.y - pad_t - pad_b

	_chart_canvas.draw_line(Vector2(pad_l, pad_t), Vector2(pad_l, pad_t + h), Palette.AXIS_COLOR, 1.1)
	_chart_canvas.draw_line(Vector2(pad_l, pad_t + h), Vector2(pad_l + w, pad_t + h), Palette.AXIS_COLOR, 1.1)
	# 0.5 Nash target line
	var y05 := pad_t + h * 0.5
	_chart_canvas.draw_line(Vector2(pad_l, y05), Vector2(pad_l + w, y05), Color(Palette.GOLD.r, Palette.GOLD.g, Palette.GOLD.b, 0.45), 1.0)
	Palette.draw_text(_chart_canvas, Palette.font_math, Vector2(6, y05 + 4), "0.5", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.GOLD)

	var n := _hist_d_real.size()
	if n < 2:
		return
	var max_x := maxi(n - 1, 15)
	var pts_r := PackedVector2Array()
	var pts_f := PackedVector2Array()
	for i in range(n):
		var x := pad_l + float(i) / float(max_x) * w
		pts_r.append(Vector2(x, pad_t + (1.0 - clampf(_hist_d_real[i], 0.0, 1.0)) * h))
		pts_f.append(Vector2(x, pad_t + (1.0 - clampf(_hist_d_fake[i], 0.0, 1.0)) * h))
	Palette.draw_glow_polyline(_chart_canvas, pts_r, Palette.EMERALD, 2.0, 0.22)
	Palette.draw_glow_polyline(_chart_canvas, pts_f, Palette.CYAN, 2.0, 0.22)
