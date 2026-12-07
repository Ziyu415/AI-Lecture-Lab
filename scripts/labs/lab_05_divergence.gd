extends LabBase
## Lab 1.5: Probability Distributions, Cross-Entropy, Forward/Reverse KL, JS & Wasserstein-1.
## Interactive 1D distribution fitting sandbox: drag Q(x) = N(mu, sigma^2) directly on canvas,
## compare Forward KL (mode-covering) vs Reverse KL (mode-seeking) and non-overlapping collapse.

enum FocusMetric { FORWARD_KL, REVERSE_KL, JS_DIV, WASSERSTEIN }

const X_MIN := -4.8
const X_MAX := 4.8
const Y_MAX := 0.72
const GRID_N := 240

var _canvas: Control
var _preset_opt: OptionButton
var _focus_opt: OptionButton
var _mu_slider: HSlider
var _mu_lbl: Label
var _sig_slider: HSlider
var _sig_lbl: Label
var _chk_integrand: CheckButton
var _chk_cdf: CheckButton
var _auto_btn: Button
var _metrics_rtl: RichTextLabel
var _auto_demo: bool = false
var _auto_timer: float = 0.0

var _preset_idx: int = 0
var _focus_metric: int = FocusMetric.FORWARD_KL
var _mu_q: float = 0.0
var _sigma_q: float = 1.05
var _show_integrand: bool = true
var _show_cdf: bool = false

# Discretized grid values
var _xs: PackedFloat64Array = PackedFloat64Array()
var _p_vals: PackedFloat64Array = PackedFloat64Array()
var _q_vals: PackedFloat64Array = PackedFloat64Array()
var _p_cdf: PackedFloat64Array = PackedFloat64Array()
var _q_cdf: PackedFloat64Array = PackedFloat64Array()

# Live computed metrics (in nats)
var _h_p: float = 0.0
var _ce_pq: float = 0.0
var _kl_fwd: float = 0.0
var _kl_rev: float = 0.0
var _js_div: float = 0.0
var _w1_dist: float = 0.0

var _dragging_peak: bool = false
var _hover_peak: bool = false
var _demo_stage: int = 0
var _anim_tween: Tween = null


func get_lab_id() -> String:
	return "lab_05"


func get_lab_title() -> String:
	return "1.5 概率分布与散度"


func _ready() -> void:
	_init_grid()
	_build_ui()
	_load_preset(0)


func _init_grid() -> void:
	_xs.resize(GRID_N)
	_p_vals.resize(GRID_N)
	_q_vals.resize(GRID_N)
	_p_cdf.resize(GRID_N)
	_q_cdf.resize(GRID_N)
	for i in range(GRID_N):
		_xs[i] = lerpf(X_MIN, X_MAX, float(i) / float(GRID_N - 1))


func _build_ui() -> void:
	var hbox := HBoxContainer.new()
	hbox.set_anchors_preset(Control.PRESET_FULL_RECT)
	hbox.add_theme_constant_override("separation", 10)
	add_child(hbox)

	# --- Left: Interactive Probability Distribution Canvas ---
	var plot_panel := PanelContainer.new()
	plot_panel.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	plot_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	plot_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.048, 0.066, 0.112, 0.92), Palette.PANEL_BORDER, 10, 1
	))
	hbox.add_child(plot_panel)

	var plot_wrap := Control.new()
	plot_wrap.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	plot_wrap.size_flags_vertical = Control.SIZE_EXPAND_FILL
	plot_panel.add_child(plot_wrap)

	_canvas = Control.new()
	_canvas.set_anchors_preset(Control.PRESET_FULL_RECT)
	_canvas.clip_contents = true
	_canvas.mouse_filter = Control.MOUSE_FILTER_STOP
	_canvas.draw.connect(_on_canvas_draw)
	_canvas.gui_input.connect(_on_canvas_input)
	plot_wrap.add_child(_canvas)

	var canvas_help := HelpBadge.new(
		"画布直接拖拽交互",
		"按住青色曲线顶点上的圆点：左右拖动改均值 μ，上下拖动改宽度 σ。",
		"[b][color=#38BDF8]交互方式[/color][/b]\n• [color=#34D399][b]翠绿曲线 P(x)[/b][/color]：真实数据分布（固定目标）。\n• [color=#38BDF8][b]青色曲线 Q(x)[/b][/color]：模型拟合的高斯分布 N(μ, σ²)。\n• 直接按住 Q(x) 顶峰发光圆点拖拽，可实时改变 μ 与 σ，观察下方 5 项分布距离指标与逐点信息差阴影的变化。\n\n按 [b]Space[/b] 可一键依次演示：Forward KL（覆盖双峰）→ Reverse KL（锁死单峰）→ 无重叠灾难（KL 爆炸 / JS 饱和）。"
	)
	canvas_help.anchor_left = 1.0
	canvas_help.anchor_right = 1.0
	canvas_help.offset_left = -28
	canvas_help.offset_right = -6
	canvas_help.offset_top = 6
	canvas_help.offset_bottom = 28
	plot_wrap.add_child(canvas_help)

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
		"真实分布 P(x)", Palette.EMERALD,
		"目标概率分布 P(x)",
		"切换双峰、单峰或偏态分布，感受单峰高斯模型 Q 拟合不同形态时的取舍。",
		"• [b]① 双峰混合[/b]：展示 Forward KL 与 Reverse KL 不对称性的王牌场景——一个单峰模型被迫面对两个孤立峰时，两种散度会给出截然不同的解！\n• [b]② 单峰正态[/b]：对应 VAE 先验匹配 N(0, I) 与交叉熵分解。\n• [b]③ 偏态混合[/b]：主峰高、次峰矮，观察均值匹配与主峰锁定的差异。"
	))

	_preset_opt = Palette.make_option_button()
	_preset_opt.add_item("① 双峰分布", 0)
	_preset_opt.add_item("② 单峰正态", 1)
	_preset_opt.add_item("③ 偏态混合", 2)
	_preset_opt.select(0)
	_preset_opt.item_selected.connect(_load_preset)
	svb.add_child(_preset_opt)

	svb.add_child(Palette.make_section_header(
		"核心展示度量", Palette.GOLD,
		"四种分布距离的本质区别",
		"切换底部公式栏聚焦展示的度量，并控制画布上的阴影可视化内容。",
		"• [color=#38BDF8][b]Forward KL · D_KL(P ‖ Q)[/b][/color]：只要 P(x)>0 就绝不允许 Q(x)≈0，否则 log(P/Q) 趋于无穷——因此被迫「拉宽覆盖所有峰」（Mode-Covering，易模糊）。\n• [color=#FBBF24][b]Reverse KL · D_KL(Q ‖ P)[/b][/color]：只要 Q(x)>0 就绝不允许落在 P(x)≈0 的空谷——因此被迫「收缩锁死单个峰」（Mode-Seeking，丢多样性）。\n• [color=#A78BFA][b]JS 散度[/b][/color]：对称且有界 [0, ln 2]，但两分布不重叠时恒为 0.693、梯度归零。\n• [color=#FB7185][b]Wasserstein-1[/b][/color]：把一堆土搬成另一堆土的最小搬运功，即使完全不重叠仍有平滑梯度！"
	))

	_focus_opt = Palette.make_option_button()
	_focus_opt.add_item("Forward KL · D_KL(P ‖ Q)", FocusMetric.FORWARD_KL)
	_focus_opt.add_item("Reverse KL · D_KL(Q ‖ P)", FocusMetric.REVERSE_KL)
	_focus_opt.add_item("JS 散度 · D_JS(P ‖ Q)", FocusMetric.JS_DIV)
	_focus_opt.add_item("Wasserstein-1 · W₁(P, Q)", FocusMetric.WASSERSTEIN)
	_focus_opt.select(FocusMetric.FORWARD_KL)
	_focus_opt.item_selected.connect(func(idx: int) -> void:
		_focus_metric = idx
		_chk_cdf.set_pressed_no_signal(idx == FocusMetric.WASSERSTEIN)
		_show_cdf = (idx == FocusMetric.WASSERSTEIN)
		_update_metrics_and_formula()
		_canvas.queue_redraw()
	)
	svb.add_child(_focus_opt)

	svb.add_child(HSeparator.new())
	svb.add_child(Palette.make_section_label("模型分布 Q(x) = N(μ, σ²)", Palette.CYAN))

	var mu_hdr := Palette.make_param_header("均值 μ", Palette.CYAN)
	svb.add_child(mu_hdr["row"])
	_mu_lbl = mu_hdr["value_label"]

	_mu_slider = HSlider.new()
	_mu_slider.min_value = -3.8
	_mu_slider.max_value = 3.8
	_mu_slider.step = 0.02
	_mu_slider.value = _mu_q
	_mu_slider.value_changed.connect(func(v: float) -> void:
		_mu_q = v
		_recompute_all()
		pulse_symbol("Q", 0.55)
	)
	svb.add_child(_mu_slider)

	var sig_hdr := Palette.make_param_header("标准差 σ", Palette.VIOLET)
	svb.add_child(sig_hdr["row"])
	_sig_lbl = sig_hdr["value_label"]

	_sig_slider = HSlider.new()
	_sig_slider.min_value = 0.25
	_sig_slider.max_value = 2.60
	_sig_slider.step = 0.02
	_sig_slider.value = _sigma_q
	_sig_slider.value_changed.connect(func(v: float) -> void:
		_sigma_q = v
		_recompute_all()
		pulse_symbol("Q", 0.55)
	)
	svb.add_child(_sig_slider)

	# One-click didactic comparison buttons
	var btn_grid := GridContainer.new()
	btn_grid.columns = 2
	btn_grid.add_theme_constant_override("h_separation", 6)
	btn_grid.add_theme_constant_override("v_separation", 6)
	svb.add_child(btn_grid)

	var b_fkl := Button.new()
	b_fkl.text = "最优 Forward KL"
	b_fkl.focus_mode = Control.FOCUS_NONE
	b_fkl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	b_fkl.pressed.connect(_animate_to_forward_kl_opt)
	btn_grid.add_child(b_fkl)

	var b_rkl := Button.new()
	b_rkl.text = "最优 Reverse KL"
	b_rkl.focus_mode = Control.FOCUS_NONE
	b_rkl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	b_rkl.pressed.connect(_animate_to_reverse_kl_opt)
	btn_grid.add_child(b_rkl)

	var b_far := Button.new()
	b_far.text = "拉开无重叠"
	b_far.focus_mode = Control.FOCUS_NONE
	b_far.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	b_far.pressed.connect(_animate_to_disjoint)
	btn_grid.add_child(b_far)

	var b_step := Button.new()
	b_step.text = "演示下一步"
	b_step.focus_mode = Control.FOCUS_NONE
	b_step.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	b_step.pressed.connect(step_forward)
	btn_grid.add_child(b_step)

	_auto_btn = Button.new()
	_auto_btn.text = "▶ 自动循环演示"
	_auto_btn.toggle_mode = true
	_auto_btn.focus_mode = Control.FOCUS_NONE
	_auto_btn.toggled.connect(func(v: bool) -> void:
		_auto_demo = v
		_auto_timer = 0.0
		_auto_btn.text = "⏸ 暂停演示" if v else "▶ 自动循环演示"
		if v:
			step_forward()
	)
	svb.add_child(_auto_btn)

	var t_int := Palette.make_toggle_with_help(
		"逐点散度贡献阴影", true,
		"逐点散度贡献图",
		"在曲线下方着色显示每个位置 x 对当前散度的贡献强度。",
		"• 聚焦 Forward KL 时，暖金色阴影表示 P(x)·log(P/Q) > 0（模型漏覆盖真实概率的区域，代价极高）。\n• 聚焦 Reverse KL 时，高亮落在真实分布空谷里的模型概率 Q(x)，解释为何模型会迅速缩回单峰。"
	)
	_chk_integrand = t_int["check"]
	_chk_integrand.toggled.connect(func(v: bool) -> void:
		_show_integrand = v
		_canvas.queue_redraw()
	)
	svb.add_child(t_int["row"])

	var t_cdf := Palette.make_toggle_with_help(
		"叠加累积分布 CDF", false,
		"Wasserstein-1 与 CDF 面积",
		"一维下，Wasserstein-1 距离在数学上精确等于两条 CDF 曲线之间夹住的面积！",
		"[b][color=#FB7185]优美的几何等价[/color][/b]\nW₁(P, Q) = ∫ |F_P(x) - F_Q(x)| dx。\n\n即使两个概率密度峰完全不重叠，它们的累积分布函数（CDF）之间依然夹着一块清晰、随距离线性增长的珊瑚色面积，因此始终能给出稳定梯度！"
	)
	_chk_cdf = t_cdf["check"]
	_chk_cdf.toggled.connect(func(v: bool) -> void:
		_show_cdf = v
		_canvas.queue_redraw()
	)
	svb.add_child(t_cdf["row"])

	svb.add_child(HSeparator.new())
	svb.add_child(Palette.make_section_header(
		"实时信息论与距离读数", Palette.CORAL,
		"读懂交叉熵与散度关系",
		"交叉熵恒等于真实熵 H(P) 加上 Forward KL：H(P, Q) = H(P) + D_KL(P ‖ Q)。",
		"• 真实熵 [color=#34D399]H(P)[/color] 只由数据本身决定，调 Q 时它纹丝不动。\n• 因此最小化交叉熵与最小化 [color=#38BDF8]Forward KL[/color] 完全等价——这就是为什么分类交叉熵与大模型 Next-Token Loss 本质都在做分布匹配。\n• 注意对比 [color=#38BDF8]D_KL(P‖Q)[/color] 与 [color=#FBBF24]D_KL(Q‖P)[/color] 的数值差异：KL 散度是不对称的，不是严格意义上的距离。"
	))

	_metrics_rtl = RichTextLabel.new()
	_metrics_rtl.bbcode_enabled = true
	_metrics_rtl.fit_content = true
	_metrics_rtl.scroll_active = false
	_metrics_rtl.add_theme_font_override("normal_font", Palette.font_math)
	_metrics_rtl.add_theme_font_size_override("normal_font_size", 12)
	svb.add_child(_metrics_rtl)


func _gauss(x: float, mu: float, sig: float) -> float:
	var z := (x - mu) / maxf(sig, 0.05)
	return exp(-0.5 * z * z) / (maxf(sig, 0.05) * sqrt(TAU))


func _eval_p(x: float) -> float:
	if _preset_idx == 0:
		return 0.5 * _gauss(x, -1.65, 0.52) + 0.5 * _gauss(x, 1.65, 0.52)
	elif _preset_idx == 1:
		return _gauss(x, 0.0, 0.95)
	else:
		return 0.72 * _gauss(x, -1.25, 0.50) + 0.28 * _gauss(x, 1.85, 0.68)


func _load_preset(idx: int) -> void:
	_preset_idx = idx
	_demo_stage = 0
	var dx := (X_MAX - X_MIN) / float(GRID_N - 1)
	var sum_p := 0.0
	for i in range(GRID_N):
		var v := _eval_p(_xs[i])
		_p_vals[i] = v
		sum_p += v * dx
	# Normalize strictly on grid so numerical integrals are exact
	var acc := 0.0
	for i in range(GRID_N):
		_p_vals[i] /= maxf(sum_p, 1e-9)
		acc += _p_vals[i] * dx
		_p_cdf[i] = clampf(acc, 0.0, 1.0)

	_mu_q = -0.35 if idx == 0 else 1.25
	_sigma_q = 0.85
	_sync_sliders()
	_recompute_all()


func _sync_sliders() -> void:
	_mu_slider.set_value_no_signal(_mu_q)
	_sig_slider.set_value_no_signal(_sigma_q)
	_mu_lbl.text = "%+.2f" % _mu_q
	_sig_lbl.text = "%.2f" % _sigma_q


func _recompute_all() -> void:
	_mu_lbl.text = "%+.2f" % _mu_q
	_sig_lbl.text = "%.2f" % _sigma_q
	var dx := (X_MAX - X_MIN) / float(GRID_N - 1)
	var sum_q := 0.0
	for i in range(GRID_N):
		var v := _gauss(_xs[i], _mu_q, _sigma_q)
		_q_vals[i] = v
		sum_q += v * dx

	var acc_q := 0.0
	for i in range(GRID_N):
		_q_vals[i] /= maxf(sum_q, 1e-9)
		acc_q += _q_vals[i] * dx
		_q_cdf[i] = clampf(acc_q, 0.0, 1.0)

	var eps := 1e-12
	var hp := 0.0
	var cepq := 0.0
	var klf := 0.0
	var klr := 0.0
	var js := 0.0
	var w1 := 0.0

	for i in range(GRID_N):
		var p := maxf(float(_p_vals[i]), eps)
		var q := maxf(float(_q_vals[i]), eps)
		var m := 0.5 * (p + q)
		hp += -p * log(p) * dx
		cepq += -p * log(q) * dx
		klf += p * log(p / q) * dx
		klr += q * log(q / p) * dx
		js += 0.5 * (p * log(p / m) + q * log(q / m)) * dx
		w1 += absf(float(_p_cdf[i]) - float(_q_cdf[i])) * dx

	_h_p = hp
	_ce_pq = cepq
	_kl_fwd = maxf(0.0, klf)
	_kl_rev = maxf(0.0, klr)
	_js_div = clampf(js, 0.0, log(2.0))
	_w1_dist = w1

	_update_metrics_and_formula()
	_canvas.queue_redraw()


func _tween_q(target_mu: float, target_sig: float, metric_focus: int) -> void:
	if _anim_tween != null and _anim_tween.is_valid():
		_anim_tween.kill()
	_focus_metric = metric_focus
	_focus_opt.select(metric_focus)
	_show_cdf = (metric_focus == FocusMetric.WASSERSTEIN)
	_chk_cdf.set_pressed_no_signal(_show_cdf)

	var start_mu := _mu_q
	var start_sig := _sigma_q
	_anim_tween = create_tween()
	_anim_tween.tween_method(func(t: float) -> void:
		_mu_q = lerpf(start_mu, target_mu, t)
		_sigma_q = lerpf(start_sig, target_sig, t)
		_sync_sliders()
		_recompute_all()
	, 0.0, 1.0, 0.72).set_trans(Tween.TRANS_CUBIC).set_ease(Tween.EASE_IN_OUT)
	pulse_symbol("Q", 0.9)
	pulse_symbol("div", 0.9)


func _animate_to_forward_kl_opt() -> void:
	# Analytical Forward KL optimum for Gaussian Q: exact mean & std of P!
	var dx := (X_MAX - X_MIN) / float(GRID_N - 1)
	var mean_p := 0.0
	for i in range(GRID_N):
		mean_p += _xs[i] * float(_p_vals[i]) * dx
	var var_p := 0.0
	for i in range(GRID_N):
		var d := _xs[i] - mean_p
		var_p += d * d * float(_p_vals[i]) * dx
	_tween_q(mean_p, clampf(sqrt(var_p), 0.25, 2.6), FocusMetric.FORWARD_KL)


func _animate_to_reverse_kl_opt() -> void:
	# Lock onto dominant/nearest mode of P!
	if _preset_idx == 0:
		var side := -1.65 if _mu_q <= 0.0 else 1.65
		_tween_q(side, 0.52, FocusMetric.REVERSE_KL)
	elif _preset_idx == 1:
		_tween_q(0.0, 0.95, FocusMetric.REVERSE_KL)
	else:
		_tween_q(-1.25, 0.50, FocusMetric.REVERSE_KL)


func _animate_to_disjoint() -> void:
	_tween_q(3.55, 0.36, FocusMetric.WASSERSTEIN)


func step_forward() -> void:
	_demo_stage = (_demo_stage + 1) % 3
	if _demo_stage == 1:
		_animate_to_forward_kl_opt()
	elif _demo_stage == 2:
		_animate_to_reverse_kl_opt()
	else:
		_animate_to_disjoint()


func reset_lab() -> void:
	_auto_demo = false
	if _auto_btn != null:
		_auto_btn.set_pressed_no_signal(false)
		_auto_btn.text = "▶ 自动循环演示"
	_load_preset(_preset_idx)


func _process(delta: float) -> void:
	if not _auto_demo:
		return
	_auto_timer += delta
	if _auto_timer >= 2.3:
		_auto_timer = 0.0
		step_forward()


func _update_metrics_and_formula() -> void:
	var klf_str := "%.3f" % _kl_fwd if _kl_fwd < 25.0 else "> 25.0 (∞!)"
	var klr_str := "%.3f" % _kl_rev if _kl_rev < 25.0 else "> 25.0 (∞!)"
	var js_note := " [饱和!]" if _js_div > 0.675 else ""

	_metrics_rtl.text = (
		"[color=%s]真实熵 H(P):[/color] %.3f\n" +
		"[color=%s]交叉熵 H(P,Q):[/color] %.3f\n" +
		"[color=%s]Forward KL(P‖Q):[/color] %s\n" +
		"[color=%s]Reverse KL(Q‖P):[/color] %s\n" +
		"[color=%s]JS(P‖Q):[/color] %.3f%s\n" +
		"[color=%s]Wasserstein W₁:[/color] %.3f"
	) % [
		Palette.HEX_EMERALD, _h_p,
		Palette.HEX_TEXT, minf(_ce_pq, 99.9),
		Palette.HEX_CYAN, klf_str,
		Palette.HEX_GOLD, klr_str,
		Palette.HEX_VIOLET, _js_div, js_note,
		Palette.HEX_CORAL, _w1_dist
	]

	match _focus_metric:
		FocusMetric.FORWARD_KL:
			emit_formula(
				"前向散度 · Forward KL & Cross-Entropy",
				[
					{"key": "div", "text": "D_KL(", "color": Palette.HEX_CYAN},
					{"key": "P", "text": "P", "color": Palette.HEX_EMERALD},
					{"key": "div", "text": " ‖ ", "color": Palette.HEX_TEXT},
					{"key": "Q", "text": "Q", "color": Palette.HEX_CYAN},
					{"key": "div", "text": ")", "color": Palette.HEX_CYAN},
					{"key": "", "text": " = ∫ ", "color": Palette.HEX_TEXT},
					{"key": "P", "text": "P(x)", "color": Palette.HEX_EMERALD},
					{"key": "", "text": " log(", "color": Palette.HEX_TEXT},
					{"key": "P", "text": "P", "color": Palette.HEX_EMERALD},
					{"key": "", "text": "/", "color": Palette.HEX_TEXT},
					{"key": "Q", "text": "Q", "color": Palette.HEX_CYAN},
					{"key": "", "text": ") dx  =  H(P,Q) - H(P)", "color": Palette.HEX_TEXT}
				],
				"[color=%s]D_KL(P‖Q)=%s[/color]  [color=%s]H(P,Q)=%.3f[/color]  [color=%s]H(P)=%.3f[/color]  [color=%s]μ=%+.2f σ=%.2f[/color]" % [
					Palette.HEX_CYAN, klf_str, Palette.HEX_TEXT, minf(_ce_pq, 99.9),
					Palette.HEX_EMERALD, _h_p, Palette.HEX_VIOLET, _mu_q, _sigma_q
				],
				"Forward KL 强迫 Q 覆盖所有 P>0 的区域，双峰下会拉宽取平均（Mode-Covering）。",
				"衡量用模型 Q 替代真实分布 P 时平均多付出的编码代价（单位：nat）。",
				"[b][color=#38BDF8]一、逐符号拆解[/color][/b]\n• [color=#34D399][b]P(x)[/b][/color]：真实数据分布的权重——只有真实样本出现的地方（P>0）才计入惩罚。\n• [color=#38BDF8][b]Q(x)[/b][/color]：模型预测分布 N(μ, σ²)。\n• [b]log(P(x) / Q(x))[/b]：信息惊讶度差值——若某处 P>0 而 Q→0，该项直接冲向 +∞！\n• [b]H(P, Q) - H(P)[/b]：交叉熵减去真实分布固定熵 H(P)。因此分类与大模型预训练最小化交叉熵，本质就是在最小化 Forward KL。\n\n[b][color=#FBBF24]二、几何行为[/color][/b]\n因为绝不敢漏掉任何一个真实峰，Q 在面对双峰时会被迫拉宽盖住两座峰，导致中间原本没样本的空谷也分到了概率。"
			)
		FocusMetric.REVERSE_KL:
			emit_formula(
				"反向散度 · Reverse KL",
				[
					{"key": "div", "text": "D_KL(", "color": Palette.HEX_GOLD},
					{"key": "Q", "text": "Q", "color": Palette.HEX_CYAN},
					{"key": "div", "text": " ‖ ", "color": Palette.HEX_TEXT},
					{"key": "P", "text": "P", "color": Palette.HEX_EMERALD},
					{"key": "div", "text": ")", "color": Palette.HEX_GOLD},
					{"key": "", "text": " = ∫ ", "color": Palette.HEX_TEXT},
					{"key": "Q", "text": "Q(x)", "color": Palette.HEX_CYAN},
					{"key": "", "text": " log(", "color": Palette.HEX_TEXT},
					{"key": "Q", "text": "Q", "color": Palette.HEX_CYAN},
					{"key": "", "text": "/", "color": Palette.HEX_TEXT},
					{"key": "P", "text": "P", "color": Palette.HEX_EMERALD},
					{"key": "", "text": ") dx", "color": Palette.HEX_TEXT}
				],
				"[color=%s]D_KL(Q‖P)=%s[/color]  [color=%s]D_KL(P‖Q)=%s[/color]  [color=%s]μ=%+.2f σ=%.2f[/color]" % [
					Palette.HEX_GOLD, klr_str, Palette.HEX_CYAN, klf_str, Palette.HEX_VIOLET, _mu_q, _sigma_q
				],
				"Reverse KL 严惩 Q 落在 P≈0 的空谷，会锁死单一高峰（Mode-Seeking）。",
				"权重换成 Q(x) 而非 P(x)：宁可放弃另一座真峰，也绝不把概率浪费在错误区域。",
				"[b][color=#FBBF24]一、逐符号拆解[/color][/b]\n• [color=#38BDF8][b]Q(x)[/b][/color]：积分按模型自身分布加权——只要 Q 在某处为 0，即使 P 很高也不会挨罚！\n• [b]log(Q(x) / P(x))[/b]：只要模型敢在 P≈0 的空白处分配概率，代价立即暴涨。\n\n[b][color=#34D399]二、为何在 VAE 与 RLHF 中无处不在？[/color][/b]\n• [b]变分推断 / VAE[/b] 与 [b]RLHF 对齐[/b] 中只能从模型分布 Q 采样，因此天然优化 Reverse KL。\n• 这也解释了为什么经过 RLHF 对齐后的大模型回答更精准聚焦，但生成多样性往往比基座预训练模型下降（Mode-Seeking 效应）。"
			)
		FocusMetric.JS_DIV:
			emit_formula(
				"对称散度 · Jensen-Shannon Divergence",
				[
					{"key": "div", "text": "D_JS(P ‖ Q)", "color": Palette.HEX_VIOLET},
					{"key": "", "text": " = ½ D_KL(", "color": Palette.HEX_TEXT},
					{"key": "P", "text": "P", "color": Palette.HEX_EMERALD},
					{"key": "", "text": "‖M) + ½ D_KL(", "color": Palette.HEX_TEXT},
					{"key": "Q", "text": "Q", "color": Palette.HEX_CYAN},
					{"key": "", "text": "‖M)  ,  M = ½(P+Q)", "color": Palette.HEX_TEXT}
				],
				"[color=%s]D_JS=%.4f[/color]  [color=%s]max=ln(2)≈0.6931[/color]  [color=%s]W₁=%.3f[/color]" % [
					Palette.HEX_VIOLET, _js_div, Palette.HEX_MUTED, Palette.HEX_CORAL, _w1_dist
				],
				"JS 散度对称且有上界 ln(2)，但两分布无重叠时恒等于 0.693，梯度归零。",
				"取 P 与 Q 的平均分布 M=(P+Q)/2 作桥梁，让散度对称且永不爆炸。",
				"[b][color=#A78BFA]一、逐符号拆解[/color][/b]\n• [b]M = ½(P + Q)[/b]：真实分布与模型分布的混合中点。\n• [color=#A78BFA][b]D_JS(P ‖ Q)[/b][/color]：对称度量，满足 D_JS(P‖Q) = D_JS(Q‖P)，且严格落在 [0, ln 2 ≈ 0.693] 之间。\n\n[b][color=#FB7185]二、经典 GAN 的梯度消失陷阱[/color][/b]\n原始 GAN 在最优判别器下等价于最小化 JS 散度。点「拉开无重叠」可以看到：一旦 P 和 Q 分开，JS 直接卡死在 0.693 一片平顶，对 μ 求导为 0，生成器根本不知道该往哪边移动！"
			)
		FocusMetric.WASSERSTEIN:
			emit_formula(
				"推土机距离 · Wasserstein-1 Distance",
				[
					{"key": "div", "text": "W₁(", "color": Palette.HEX_CORAL},
					{"key": "P", "text": "P", "color": Palette.HEX_EMERALD},
					{"key": "", "text": ", ", "color": Palette.HEX_TEXT},
					{"key": "Q", "text": "Q", "color": Palette.HEX_CYAN},
					{"key": "div", "text": ")", "color": Palette.HEX_CORAL},
					{"key": "", "text": " = ∫ | F_", "color": Palette.HEX_TEXT},
					{"key": "P", "text": "P", "color": Palette.HEX_EMERALD},
					{"key": "", "text": "(x) - F_", "color": Palette.HEX_TEXT},
					{"key": "Q", "text": "Q", "color": Palette.HEX_CYAN},
					{"key": "", "text": "(x) | dx", "color": Palette.HEX_TEXT}
				],
				"[color=%s]W₁=%.4f[/color]  [color=%s]D_JS=%.4f[/color]  [color=%s]μ=%+.2f σ=%.2f[/color]" % [
					Palette.HEX_CORAL, _w1_dist, Palette.HEX_VIOLET, _js_div, Palette.HEX_CYAN, _mu_q, _sigma_q
				],
				"把 Q 这堆土搬成 P 的最小代价；即使两分布完全分离，依然给出平滑梯度。",
				"最优传输（Optimal Transport）核心度量：直接感知几何空间上的远近。",
				"[b][color=#FB7185]一、逐符号拆解[/color][/b]\n• [color=#34D399][b]F_P(x)[/b][/color] / [color=#38BDF8][b]F_Q(x)[/b][/color]：分布 P 与 Q 的累积分布函数（CDF，曲线左侧总面积）。\n• [color=#FB7185][b]W₁(P, Q)[/b][/color]：1-Wasserstein 距离（推土机距离），在一维情况下恰好等于两条 CDF 曲线之间夹住的面积！\n\n[b][color=#34D399]二、为何现代生成模型偏爱最优传输？[/color][/b]\n对比「拉开无重叠」：当 KL 爆炸、JS 卡死在 0.693 梯度归零时，W₁ 随两峰间距平滑线性增长，始终指明搬运方向——这也是 WGAN 与最新 Flow Matching（流匹配）的理论基石。"
			)


func _math_to_px(x: float, y: float) -> Vector2:
	var sz := _canvas.size
	var pad_l := 44.0
	var pad_r := 24.0
	var pad_t := 42.0
	var pad_b := 36.0
	var w := maxf(sz.x - pad_l - pad_r, 40.0)
	var h := maxf(sz.y - pad_t - pad_b, 40.0)
	var u := (x - X_MIN) / (X_MAX - X_MIN)
	var v := 1.0 - (y / Y_MAX)
	return Vector2(pad_l + u * w, pad_t + v * h)


func _px_to_math(px: Vector2) -> Vector2:
	var sz := _canvas.size
	var pad_l := 44.0
	var pad_r := 24.0
	var pad_t := 42.0
	var pad_b := 36.0
	var w := maxf(sz.x - pad_l - pad_r, 40.0)
	var h := maxf(sz.y - pad_t - pad_b, 40.0)
	var u := clampf((px.x - pad_l) / w, 0.0, 1.0)
	var v := clampf((px.y - pad_t) / h, 0.0, 1.0)
	return Vector2(lerpf(X_MIN, X_MAX, u), lerpf(Y_MAX, 0.0, v))


func _get_q_peak_px() -> Vector2:
	var peak_y := minf(_gauss(_mu_q, _mu_q, _sigma_q), Y_MAX * 0.96)
	return _math_to_px(_mu_q, peak_y)


func _on_canvas_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var mb: InputEventMouseButton = event
		if mb.button_index == MOUSE_BUTTON_LEFT:
			if mb.pressed:
				var d := mb.position.distance_to(_get_q_peak_px())
				if d < 24.0:
					_dragging_peak = true
				else:
					var mp := _px_to_math(mb.position)
					_mu_q = clampf(mp.x, -3.8, 3.8)
					_dragging_peak = true
					_sync_sliders()
					_recompute_all()
					pulse_symbol("Q", 0.5)
			else:
				_dragging_peak = false
	elif event is InputEventMouseMotion:
		var mm: InputEventMouseMotion = event
		if _dragging_peak:
			var mp := _px_to_math(mm.position)
			_mu_q = clampf(mp.x, -3.8, 3.8)
			# Peak height of N(mu, sigma^2) is 1 / (sigma * sqrt(2*pi)) => sigma = 1 / (h * sqrt(2*pi))
			if mp.y > 0.14:
				_sigma_q = clampf(1.0 / (mp.y * sqrt(TAU)), 0.25, 2.60)
			_sync_sliders()
			_recompute_all()
			pulse_symbol("Q", 0.35)
		else:
			var hov := mm.position.distance_to(_get_q_peak_px()) < 22.0
			if hov != _hover_peak:
				_hover_peak = hov
				_canvas.queue_redraw()


func _on_canvas_draw() -> void:
	var sz := _canvas.size
	if sz.x < 60.0 or sz.y < 60.0:
		return

	# 1. Axes & grid
	for gx: float in [-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0]:
		var p_t := _math_to_px(gx, Y_MAX)
		var p_b := _math_to_px(gx, 0.0)
		_canvas.draw_line(p_t, p_b, Palette.AXIS_COLOR if is_zero_approx(gx) else Palette.GRID_DIM, 1.4 if is_zero_approx(gx) else 1.0)
		Palette.draw_text(_canvas, Palette.font_math, Vector2(p_b.x - 8.0, p_b.y + 16.0), "%d" % int(gx), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_DIM)

	for gy: float in [0.0, 0.2, 0.4, 0.6]:
		var p_l := _math_to_px(X_MIN, gy)
		var p_r := _math_to_px(X_MAX, gy)
		_canvas.draw_line(p_l, p_r, Palette.AXIS_COLOR if is_zero_approx(gy) else Palette.GRID_DIM, 1.5 if is_zero_approx(gy) else 1.0)
		Palette.draw_text(_canvas, Palette.font_math, Vector2(8.0, p_l.y + 4.0), "%.1f" % gy, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_DIM)

	# 2. Optional CDF + Wasserstein-1 shaded area between F_P and F_Q
	if _show_cdf:
		var scale_cdf := Y_MAX * 0.92
		var fp_pts := PackedVector2Array()
		var fq_pts := PackedVector2Array()
		for i in range(GRID_N):
			fp_pts.append(_math_to_px(_xs[i], float(_p_cdf[i]) * scale_cdf))
			fq_pts.append(_math_to_px(_xs[i], float(_q_cdf[i]) * scale_cdf))
		# Fill shaded area between CDFs (literally W1 area!)
		for i in range(GRID_N - 1):
			var quad := PackedVector2Array([fp_pts[i], fp_pts[i + 1], fq_pts[i + 1], fq_pts[i]])
			_canvas.draw_colored_polygon(quad, Color(Palette.CORAL.r, Palette.CORAL.g, Palette.CORAL.b, 0.22))
		_canvas.draw_polyline(fp_pts, Color(Palette.EMERALD.r, Palette.EMERALD.g, Palette.EMERALD.b, 0.72), 1.8, true)
		_canvas.draw_polyline(fq_pts, Color(Palette.CYAN.r, Palette.CYAN.g, Palette.CYAN.b, 0.72), 1.8, true)

	# 3. Pointwise divergence integrand shading
	if _show_integrand and not _show_cdf:
		var eps := 1e-8
		for i in range(GRID_N - 1):
			var p := maxf(float(_p_vals[i]), eps)
			var q := maxf(float(_q_vals[i]), eps)
			var contrib := 0.0
			var tint := Palette.GOLD
			if _focus_metric == FocusMetric.FORWARD_KL:
				contrib = p * log(p / q)
				tint = Palette.CORAL if contrib >= 0.0 else Palette.VIOLET
			elif _focus_metric == FocusMetric.REVERSE_KL:
				contrib = q * log(q / p)
				tint = Palette.GOLD if contrib >= 0.0 else Palette.VIOLET
			else:
				var m := 0.5 * (p + q)
				contrib = 0.5 * (p * log(p / m) + q * log(q / m))
				tint = Palette.VIOLET
			var h_bar := clampf(absf(contrib) * 0.55, 0.0, Y_MAX * 0.85)
			if h_bar > 0.004:
				var a0 := _math_to_px(_xs[i], 0.0)
				var a1 := _math_to_px(_xs[i + 1], 0.0)
				var b1 := _math_to_px(_xs[i + 1], h_bar)
				var b0 := _math_to_px(_xs[i], h_bar)
				_canvas.draw_colored_polygon(PackedVector2Array([a0, a1, b1, b0]), Color(tint.r, tint.g, tint.b, 0.24))

	# 4. Soft fills under P and Q
	var p_line := PackedVector2Array()
	var q_line := PackedVector2Array()
	var p_poly := PackedVector2Array([_math_to_px(X_MIN, 0.0)])
	var q_poly := PackedVector2Array([_math_to_px(X_MIN, 0.0)])
	for i in range(GRID_N):
		var pt_p := _math_to_px(_xs[i], minf(float(_p_vals[i]), Y_MAX))
		var pt_q := _math_to_px(_xs[i], minf(float(_q_vals[i]), Y_MAX))
		p_line.append(pt_p)
		q_line.append(pt_q)
		p_poly.append(pt_p)
		q_poly.append(pt_q)
	p_poly.append(_math_to_px(X_MAX, 0.0))
	q_poly.append(_math_to_px(X_MAX, 0.0))

	_canvas.draw_colored_polygon(p_poly, Color(Palette.EMERALD.r, Palette.EMERALD.g, Palette.EMERALD.b, 0.14))
	_canvas.draw_colored_polygon(q_poly, Color(Palette.CYAN.r, Palette.CYAN.g, Palette.CYAN.b, 0.14))

	# 5. Glowing curves P(x) and Q(x)
	Palette.draw_glow_polyline(_canvas, p_line, Palette.EMERALD, 3.0, 0.28)
	Palette.draw_glow_polyline(_canvas, q_line, Palette.CYAN, 3.0, 0.32)

	# 6. Wasserstein transport arrow when distributions separate
	var mean_p := 0.0
	var dx := (X_MAX - X_MIN) / float(GRID_N - 1)
	for i in range(GRID_N):
		mean_p += _xs[i] * float(_p_vals[i]) * dx
	if absf(_mu_q - mean_p) > 0.65 and (_focus_metric == FocusMetric.WASSERSTEIN or _js_div > 0.62):
		var a_from := _math_to_px(_mu_q, Y_MAX * 0.80)
		var a_to := _math_to_px(mean_p, Y_MAX * 0.80)
		Palette.draw_glow_arrow(_canvas, a_from, a_to, Palette.CORAL, 2.4, 10.0)
		var mid_x := (a_from.x + a_to.x) * 0.5
		Palette.draw_text(_canvas, Palette.font_math, Vector2(mid_x - 36.0, a_from.y - 8.0), "W₁ = %.2f" % _w1_dist, HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CORAL)

	# 7. Draggable handle on Q(x) peak
	var peak_px := _get_q_peak_px()
	var base_px := _math_to_px(_mu_q, 0.0)
	_canvas.draw_line(base_px, peak_px, Color(Palette.CYAN.r, Palette.CYAN.g, Palette.CYAN.b, 0.45), 1.4)
	Palette.draw_glow_dot(_canvas, peak_px, 9.0 if (_hover_peak or _dragging_peak) else 7.2, Palette.CYAN, Color.WHITE)
	Palette.draw_text(_canvas, Palette.font_math, peak_px + Vector2(12.0, -4.0), "μ=%+.2f, σ=%.2f" % [_mu_q, _sigma_q], HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.SKY_LIGHT)

	# 8. Top legend
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(52, 22), "━ 真实分布 P(x)", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.EMERALD)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(182, 22), "━ 模型分布 Q(x) = N(μ, σ²)", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.CYAN)
	if _show_cdf:
		Palette.draw_text(_canvas, Palette.font_bold, Vector2(390, 22), "■ W₁ = ∫|F_P - F_Q|dx", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.CORAL)
