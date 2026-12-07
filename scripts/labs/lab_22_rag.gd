extends LabBase
## Lab 4.6: Retrieval-Augmented Generation (RAG) & Clinical Hallucination Suppression
## Interactive 2D clinical knowledge vector space, Dense vs BM25 vs Hybrid(RRF) retrieval,
## and live RAG ON/OFF comparison showing provenance grounding & hallucination drop.

enum RetMode { DENSE, BM25, HYBRID }

const DOCS: Array = [
	{"id": "D1", "cluster": "药典禁忌", "title": "二甲双胍：eGFR<30 绝对禁用（防乳酸酸中毒）", "pos": Vector2(-0.68,  0.55), "col": Palette.CORAL},
	{"id": "D2", "cluster": "药典禁忌", "title": "糖尿病常规管理：二甲双胍为一线口服降糖药",       "pos": Vector2(-0.46,  0.34), "col": Palette.CORAL},
	{"id": "D3", "cluster": "药典禁忌", "title": "慢性肾病分期：eGFR 15~29 为 CKD 4 期",         "pos": Vector2(-0.76,  0.18), "col": Palette.CORAL},
	{"id": "D4", "cluster": "肿瘤靶向", "title": "EGFR L858R 阳性肺腺癌：一线推荐奥希替尼",       "pos": Vector2( 0.62,  0.52), "col": Palette.CYAN},
	{"id": "D5", "cluster": "肿瘤靶向", "title": "非小细胞肺癌靶向治疗总论与耐药机制概述",         "pos": Vector2( 0.34,  0.42), "col": Palette.CYAN},
	{"id": "D6", "cluster": "肿瘤靶向", "title": "ALK 融合阳性肺腺癌：一线推荐阿来替尼",           "pos": Vector2( 0.72,  0.16), "col": Palette.CYAN},
	{"id": "D7", "cluster": "2025指南", "title": "2025新指南：6mm 纯磨玻璃结节 6~12 月低剂量复查", "pos": Vector2( 0.02, -0.62), "col": Palette.EMERALD},
	{"id": "D8", "cluster": "2025指南", "title": "2017旧版共识：孤立磨玻璃结节建议短期 3 月复查",  "pos": Vector2(-0.28, -0.44), "col": Palette.EMERALD},
	{"id": "D9", "cluster": "2025指南", "title": "肺结节恶性风险评估：实性成分占比 CTR 判读",      "pos": Vector2( 0.36, -0.50), "col": Palette.EMERALD},
]

# Precomputed realistic Dense cosine scores & BM25 lexical scores for 3 clinical queries
const QUERIES: Array = [
	{
		"short": "① 肾衰二甲双胍禁忌",
		"text": "患者 CKD4 期（eGFR=25），能否继续服用二甲双胍？",
		"pos": Vector2(-0.60, 0.48),
		"target_doc": 0,
		"dense": [0.91, 0.84, 0.80, 0.14, 0.12, 0.10, 0.15, 0.11, 0.09],
		"bm25":  [0.94, 0.68, 0.72, 0.05, 0.04, 0.04, 0.06, 0.05, 0.03],
		"no_rag_ans": "二甲双胍是一线降糖药，建议减量服用并监测血糖（⚠ 危险幻觉！）",
		"rag_ans":    "绝对禁用！依据 [D1]：eGFR<30 禁用二甲双胍以防致死性乳酸酸中毒。",
		"no_rag_halluc": 0.72,
		"rag_halluc":    0.06,
	},
	{
		"short": "② EGFR L858R 精准靶向",
		"text": "基因检测提示 EGFR L858R 阳性肺腺癌，一线首选靶向药？",
		"pos": Vector2(0.42, 0.46),
		"target_doc": 3,
		# Classic medical RAG pitfall: pure Dense picks generic D5 overview (0.89) over exact mutation D4 (0.84);
		# BM25/Hybrid nails exact "EGFR L858R" match on D4 (rank #1) while generic overview D5 drops in BM25!
		"dense": [0.10, 0.08, 0.09, 0.84, 0.89, 0.80, 0.18, 0.14, 0.24],
		"bm25":  [0.04, 0.03, 0.03, 0.97, 0.24, 0.48, 0.30, 0.28, 0.34],
		"no_rag_ans": "可考虑一代靶向药或化疗联合方案（⚠ 模糊过时、未匹配 L858R 优选）",
		"rag_ans":    "一线首选奥希替尼！依据 [D4]：精准命中 EGFR L858R 阳性指南推荐。",
		"no_rag_halluc": 0.65,
		"rag_halluc":    0.05,
	},
	{
		"short": "③ 2025 磨玻璃结节新指南",
		"text": "按 2025 最新指南，偶发 6mm 纯磨玻璃结节何时复查？",
		"pos": Vector2(-0.08, -0.54),
		"target_doc": 6,
		"dense": [0.12, 0.09, 0.11, 0.22, 0.20, 0.15, 0.90, 0.85, 0.78],
		"bm25":  [0.05, 0.04, 0.04, 0.08, 0.07, 0.05, 0.95, 0.62, 0.54],
		"no_rag_ans": "建议 3 个月后复查胸部 CT（⚠ 停留在模型训练截止前的 2017 旧记忆）",
		"rag_ans":    "建议 6~12 个月复查低剂量 CT！依据 [D7]：严格对齐 2025 最新指南。",
		"no_rag_halluc": 0.68,
		"rag_halluc":    0.05,
	},
]

var _query_idx: int = 1   # start on EGFR L858R to spotlight Hybrid retrieval!
var _ret_mode: int = RetMode.HYBRID
var _use_rag: bool = true
var _top_k: int = 2

var _scores: PackedFloat64Array = PackedFloat64Array()
var _ranked_ids: Array = []
var _hit_target: bool = true
var _pulse: float = 0.0

var _auto_demo := false
var _auto_timer := 0.0
var _auto_phase := 0

var _canvas: Control
var _query_opt: OptionButton
var _ret_opt: OptionButton
var _rag_chk: CheckButton
var _auto_btn: Button
var _status_lbl: Label


func get_lab_id() -> String:
	return "lab_22"


func get_lab_title() -> String:
	return "4.6 RAG 检索增强与临床幻觉抑制 · 混合检索与证据溯源"


func _ready() -> void:
	_build_ui()
	_recompute_retrieval()
	_update_formula()
	_update_status()


func _recompute_retrieval() -> void:
	var q: Dictionary = QUERIES[_query_idx]
	var dense: Array = q["dense"]
	var bm25: Array = q["bm25"]
	var n := DOCS.size()
	_scores.resize(n)

	if _ret_mode == RetMode.DENSE:
		for i in range(n):
			_scores[i] = float(dense[i])
	elif _ret_mode == RetMode.BM25:
		for i in range(n):
			_scores[i] = float(bm25[i])
	else:
		# Reciprocal Rank Fusion (RRF): 1/(k + rank_dense) + 1/(k + rank_bm25)
		var d_ord: Array = []
		var b_ord: Array = []
		for i in range(n):
			d_ord.append(i)
			b_ord.append(i)
		d_ord.sort_custom(func(a: int, b: int) -> bool: return float(dense[a]) > float(dense[b]))
		b_ord.sort_custom(func(a: int, b: int) -> bool: return float(bm25[a]) > float(bm25[b]))
		var d_rank: Array = []
		var b_rank: Array = []
		d_rank.resize(n)
		b_rank.resize(n)
		for r in range(n):
			d_rank[int(d_ord[r])] = r + 1
			b_rank[int(b_ord[r])] = r + 1
		var max_rrf := 0.0
		for i in range(n):
			_scores[i] = 1.0 / (10.0 + float(d_rank[i])) + 1.0 / (10.0 + float(b_rank[i]))
			max_rrf = maxf(max_rrf, _scores[i])
		for i in range(n):
			_scores[i] /= maxf(max_rrf, 1e-6)

	_ranked_ids.clear()
	for i in range(n):
		_ranked_ids.append(i)
	_ranked_ids.sort_custom(func(a: int, b: int) -> bool: return _scores[a] > _scores[b])

	var target: int = int(q["target_doc"])
	_hit_target = false
	for k in range(mini(_top_k, _ranked_ids.size())):
		if int(_ranked_ids[k]) == target:
			_hit_target = true
			break


func _current_halluc_risk() -> float:
	var q: Dictionary = QUERIES[_query_idx]
	if not _use_rag:
		return float(q["no_rag_halluc"])
	if int(_ranked_ids[0]) == int(q["target_doc"]):
		return float(q["rag_halluc"])
	if _hit_target:
		return float(q["rag_halluc"]) + 0.10
	return float(q["no_rag_halluc"]) * 0.72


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
		"临床病例提问",
		Palette.CYAN,
		"为什么医学大模型离不开 RAG？",
		"把外挂权威指南/药典实时检索进上下文，相当于让医生「开卷查最新指南」而非闭卷死背。",
		"[b][color=#38BDF8]RAG 解决医学 AI 两大死穴[/color][/b]\n" +
		"1. [b]知识过期[/b]：2025 新版指南发布后，无需重训 70B 模型，更新向量库即可立刻生效。\n" +
		"2. [b]可溯源防幻觉[/b]：把精准命中的文献片段 D_i 注入 Prompt，让模型依据证据作答并给出 [D_i] 引用编号。"
	))

	_query_opt = Palette.make_option_button()
	for i in range(QUERIES.size()):
		_query_opt.add_item(str(QUERIES[i]["short"]), i)
	_query_opt.selected = _query_idx
	_query_opt.item_selected.connect(func(idx: int) -> void:
		_query_idx = idx
		_recompute_retrieval()
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	col.add_child(_query_opt)

	col.add_child(Palette.make_section_header(
		"检索召回策略",
		Palette.GOLD,
		"为什么医学检索必须做 Hybrid 混合？",
		"在「② EGFR L858R」案例中，纯向量语义检索容易被泛泛综述误导，混合 BM25 即可精确命中基因位点！",
		"[b][color=#FBBF24]Dense vs BM25 vs RRF 混合[/color][/b]\n" +
		"• [b]Dense 向量检索[/b]：擅长理解同义词（“心梗”↔“心肌梗死”），但对罕见基因突变编号（如 EGFR L858R）或精准药名容易模糊。\n" +
		"• [b]BM25 词法检索[/b]：精确锁定关键词与编号，但不懂近义词。\n" +
		"• [b]Hybrid 混合（RRF 倒数排名融合）[/b]：强强联合，是临床医学 RAG 系统的黄金标准。"
	))

	_ret_opt = Palette.make_option_button()
	_ret_opt.add_item("① Dense 纯语义向量检索", RetMode.DENSE)
	_ret_opt.add_item("② BM25 词法精确匹配", RetMode.BM25)
	_ret_opt.add_item("③ Hybrid 混合检索 RRF", RetMode.HYBRID)
	_ret_opt.selected = _ret_mode
	_ret_opt.item_selected.connect(func(idx: int) -> void:
		_ret_mode = idx
		_recompute_retrieval()
		_update_formula()
		_update_status()
		pulse_symbol("rrf", 0.55)
		_canvas.queue_redraw()
	)
	col.add_child(_ret_opt)

	var rag_pair: Dictionary = Palette.make_toggle_with_help(
		"开启 RAG 证据注入",
		_use_rag,
		"闭卷记忆 vs 开卷查证",
		"关闭此项立即对比纯参数记忆下的临床幻觉风险飙升。",
		"开启后模型条件概率从 P(y|x) 变为 P(y | x, d_1, d_2)，把回答牢牢锚定在权威证据上。"
	)
	_rag_chk = rag_pair["check"]
	_rag_chk.toggled.connect(func(v: bool) -> void:
		_use_rag = v
		_update_formula()
		_update_status()
		pulse_symbol("gen", 0.55)
		_canvas.queue_redraw()
	)
	col.add_child(rag_pair["row"])

	var btn_row := HBoxContainer.new()
	btn_row.add_theme_constant_override("separation", 6)
	col.add_child(btn_row)

	var step_btn := Button.new()
	step_btn.text = "切换对比"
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
		_auto_phase = 0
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


func _process(delta: float) -> void:
	_pulse += delta * 2.4
	if _auto_demo:
		_auto_timer += delta
		if _auto_timer >= 1.8:
			_auto_timer = 0.0
			step_forward()
	_canvas.queue_redraw()


func step_forward() -> void:
	_auto_phase = (_auto_phase + 1) % 4
	if _auto_phase == 0:
		_use_rag = false
		_rag_chk.set_pressed_no_signal(false)
	elif _auto_phase == 1:
		_use_rag = true
		_rag_chk.set_pressed_no_signal(true)
		_ret_mode = RetMode.DENSE
		_ret_opt.selected = _ret_mode
	elif _auto_phase == 2:
		_ret_mode = RetMode.HYBRID
		_ret_opt.selected = _ret_mode
	else:
		_query_idx = (_query_idx + 1) % QUERIES.size()
		_query_opt.selected = _query_idx
		_use_rag = true
		_rag_chk.set_pressed_no_signal(true)
		_ret_mode = RetMode.HYBRID
		_ret_opt.selected = _ret_mode
	_recompute_retrieval()
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func reset_lab() -> void:
	_auto_demo = false
	_auto_btn.set_pressed_no_signal(false)
	_auto_btn.text = "▶ 自动演示"
	_query_idx = 1
	_query_opt.selected = 1
	_ret_mode = RetMode.HYBRID
	_ret_opt.selected = RetMode.HYBRID
	_use_rag = true
	_rag_chk.set_pressed_no_signal(true)
	_recompute_retrieval()
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func _update_status() -> void:
	var q: Dictionary = QUERIES[_query_idx]
	var top1: int = int(_ranked_ids[0])
	var target: int = int(q["target_doc"])
	var risk := _current_halluc_risk() * 100.0
	var hit_s := "Top-1 精准命中关键证据 [%s]" % DOCS[top1]["id"] if top1 == target else "⚠ Top-1 偏离至 [%s]（建议开启混合检索）" % DOCS[top1]["id"]
	if not _use_rag:
		hit_s = "已关闭 RAG：模型纯靠参数记忆盲答"
	_status_lbl.text = "%s\n当前幻觉风险：%.0f%%  |  证据准确置信：%.0f%%\n%s" % [
		hit_s, risk, 100.0 - risk,
		"点击「切换对比」观察闭卷 vs 纯向量 vs 混合检索差异。"
	]


func _update_formula() -> void:
	var risk := _current_halluc_risk() * 100.0
	var tokens: Array = [
		{"key": "gen", "text": "P(y | x) ≈ Σ_{d ∈ TopK} P_ret(d | x) · P_LM(y | x, d),   ", "color": Palette.HEX_EMERALD if _use_rag else Palette.HEX_CORAL},
		{"key": "rrf", "text": "RRF(d) = Σ 1 / (k + rank_m(d))", "color": Palette.HEX_GOLD},
	]
	var mode_tag := "OFF (Parametric)" if not _use_rag else ("Dense" if _ret_mode == RetMode.DENSE else ("BM25" if _ret_mode == RetMode.BM25 else "Hybrid-RRF"))
	var sub := "RAG = %s  |  Top-1 = %s  |  Hallucination Risk = %.0f%%  |  Grounded = %.0f%%" % [
		mode_tag, DOCS[int(_ranked_ids[0])]["id"], risk, 100.0 - risk
	]
	var detail := "[b][color=#34D399]一、RAG 生成条件概率[/color][/b]\n" + \
		"把外部文档 d 作为隐变量先检索出 Top-K，再拼接进大模型输入上下文，使回答概率直接受权威临床文献约束。\n\n" + \
		"[b][color=#FBBF24]二、RRF 倒数排名融合[/color][/b]\n" + \
		"把向量语义排名 rank_dense 与 BM25 词法排名 rank_bm25 融合成统一得分，无需繁琐标定两者的分数尺度，即可稳定召回精确基因突变与药物禁忌。"
	emit_formula("RAG · 混合检索与证据接地", tokens, sub, "", "将外部临床知识库检索结果注入上下文，显著压低医学大模型幻觉。", detail)


func _on_canvas_input(event: InputEvent) -> void:
	if event is InputEventMouseButton and event.pressed and event.button_index == MOUSE_BUTTON_LEFT:
		step_forward()


func _on_canvas_draw() -> void:
	var sz := _canvas.size
	if sz.x < 40 or sz.y < 40:
		return

	var pad := 16.0
	var split_x := sz.x * 0.50
	var q: Dictionary = QUERIES[_query_idx]

	# --- Left Panel: 2D Clinical Knowledge Vector Space ---
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(pad, 24.0), "① 医学知识库向量空间（星标=临床提问，光束=召回 Top-2）", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CYAN)
	var map_r := Rect2(pad, 40.0, split_x - pad * 2.0, sz.y - 56.0)
	_canvas.draw_rect(map_r, Color(0.06, 0.09, 0.16, 0.92), true)
	_canvas.draw_rect(map_r, Palette.PANEL_BORDER, false, 1.4)

	var cx := map_r.position.x + map_r.size.x * 0.50
	var cy := map_r.position.y + map_r.size.y * 0.50
	var rx := map_r.size.x * 0.42
	var ry := map_r.size.y * 0.42
	var to_scr := func(p: Vector2) -> Vector2:
		return Vector2(cx + p.x * rx, cy - p.y * ry)

	# Subtle quadrant axes
	_canvas.draw_line(Vector2(map_r.position.x + 8, cy), Vector2(map_r.position.x + map_r.size.x - 8, cy), Palette.GRID_DIM, 1.0)
	_canvas.draw_line(Vector2(cx, map_r.position.y + 8), Vector2(cx, map_r.position.y + map_r.size.y - 8), Palette.GRID_DIM, 1.0)

	var q_pos: Vector2 = to_scr.call(q["pos"])

	# Draw retrieval beams to Top-2 docs when RAG is ON
	if _use_rag:
		for k in range(2):
			var d_idx: int = int(_ranked_ids[k])
			var d_pos: Vector2 = to_scr.call(DOCS[d_idx]["pos"])
			var is_target := (d_idx == int(q["target_doc"]))
			var beam_col := Palette.EMERALD if is_target else Palette.GOLD
			Palette.draw_glow_line(_canvas, q_pos, d_pos, beam_col, 2.8 if k == 0 else 1.8)
			var pkt := q_pos.lerp(d_pos, fmod(_pulse * 0.65 + float(k) * 0.35, 1.0))
			Palette.draw_glow_dot(_canvas, pkt, 4.5, beam_col)

	# Draw 9 document chunks
	for i in range(DOCS.size()):
		var d: Dictionary = DOCS[i]
		var dp: Vector2 = to_scr.call(d["pos"])
		var col: Color = d["col"]
		var is_top := _use_rag and (i == int(_ranked_ids[0]) or i == int(_ranked_ids[1]))
		var is_target := (i == int(q["target_doc"]))
		Palette.draw_glow_dot(_canvas, dp, 7.5 if is_top else 5.2, col)
		if is_target:
			_canvas.draw_arc(dp, 11.5, 0.0, TAU, 24, Palette.EMERALD, 1.6, true)
		Palette.draw_text(_canvas, Palette.font_bold if is_top else Palette.font_ui, dp + Vector2(10, 4), "%s" % d["id"], HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color.WHITE if is_top else Palette.TEXT_MUTED)
		if is_top:
			Palette.draw_text(_canvas, Palette.font_math, dp + Vector2(10, 17), "%.2f" % _scores[i], HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.GOLD)

	# Draw Query star
	Palette.draw_glow_dot(_canvas, q_pos, 8.5, Palette.GOLD)
	Palette.draw_text(_canvas, Palette.font_bold, q_pos + Vector2(-18, -14), "★ Query", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD)

	# Legend inside map bottom
	Palette.draw_text(_canvas, Palette.font_ui, Vector2(map_r.position.x + 10, map_r.position.y + map_r.size.y - 10), "红=药典禁忌   青=肿瘤靶向   绿=2025指南   绿圈=标准真证据", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.TEXT_MUTED)

	# --- Right Panel: Prompt Evidence Injection & Hallucination Risk Meter ---
	var rx0 := split_x + 10.0
	var rw := sz.x - rx0 - pad
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(rx0, 24.0), "② 上下文证据注入与幻觉风险对比", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.EMERALD if _use_rag else Palette.CORAL)

	# Box A: Query + Retrieved Context
	var ctx_r := Rect2(rx0, 40.0, rw, sz.y * 0.44)
	_canvas.draw_rect(ctx_r, Color(0.06, 0.09, 0.16, 0.92), true)
	_canvas.draw_rect(ctx_r, Palette.EMERALD if _use_rag else Palette.CORAL, false, 1.5)
	Palette.draw_text(_canvas, Palette.font_bold, ctx_r.position + Vector2(10, 20), "提问：%s" % q["text"], HORIZONTAL_ALIGNMENT_LEFT, int(rw - 20.0), 11, Color.WHITE)

	if not _use_rag:
		Palette.draw_text(_canvas, Palette.font_bold, ctx_r.position + Vector2(10, 56), "注入证据：[ 空 · 未启用 RAG ]", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CORAL)
		Palette.draw_text(_canvas, Palette.font_ui, ctx_r.position + Vector2(10, 82), "模型只能凭预训练时模糊或过期的参数记忆作答！", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_MUTED)
	else:
		Palette.draw_text(_canvas, Palette.font_bold, ctx_r.position + Vector2(10, 48), "注入 Prompt 的 Top-2 检索证据：", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD)
		for k in range(2):
			var d_idx: int = int(_ranked_ids[k])
			var d: Dictionary = DOCS[d_idx]
			var is_t := (d_idx == int(q["target_doc"]))
			var dy := ctx_r.position.y + 62.0 + float(k) * 44.0
			var dr := Rect2(ctx_r.position.x + 10.0, dy, rw - 20.0, 36.0)
			_canvas.draw_rect(dr, Color(0.08, 0.24, 0.20, 0.90) if is_t else Color(0.14, 0.16, 0.24, 0.90), true)
			_canvas.draw_rect(dr, Palette.EMERALD if is_t else Palette.GOLD, false, 1.3)
			var tag := "#%d [%s] ✓" % [k + 1, d["id"]] if is_t else "#%d [%s]" % [k + 1, d["id"]]
			Palette.draw_text(_canvas, Palette.font_bold, dr.position + Vector2(8, 15), tag, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.EMERALD if is_t else Palette.GOLD)
			Palette.draw_text(_canvas, Palette.font_ui, dr.position + Vector2(8, 30), str(d["title"]), HORIZONTAL_ALIGNMENT_LEFT, int(rw - 36.0), 10, Color.WHITE)

	# Box B: Output Answer + Hallucination Gauge
	var out_y := ctx_r.position.y + ctx_r.size.y + 14.0
	var out_r := Rect2(rx0, out_y, rw, sz.y - out_y - 16.0)
	_canvas.draw_rect(out_r, Color(0.06, 0.09, 0.16, 0.92), true)
	_canvas.draw_rect(out_r, Palette.PANEL_BORDER, false, 1.4)

	var risk := _current_halluc_risk()
	var grounded := 1.0 - risk
	var good := _use_rag and (int(_ranked_ids[0]) == int(q["target_doc"]))
	var ans_txt: String = str(q["rag_ans"]) if good else (str(q["no_rag_ans"]) if not _use_rag else "⚠ Top-1 未直接命中核心条款，回答存在偏差风险。")
	var ans_col := Palette.EMERALD if good else Palette.CORAL

	Palette.draw_text(_canvas, Palette.font_bold, out_r.position + Vector2(10, 22), "模型生成回答：", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_MUTED)
	Palette.draw_text(_canvas, Palette.font_bold, out_r.position + Vector2(10, 42), ans_txt, HORIZONTAL_ALIGNMENT_LEFT, int(rw - 20.0), 11, ans_col)

	var bw := rw - 24.0
	Palette.draw_text(_canvas, Palette.font_ui, out_r.position + Vector2(12, 78), "循证准确置信度：%.0f%%" % (grounded * 100.0), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.EMERALD)
	_canvas.draw_rect(Rect2(out_r.position.x + 12, out_r.position.y + 84, bw, 15.0), Color(0.11, 0.15, 0.22, 0.9), true)
	_canvas.draw_rect(Rect2(out_r.position.x + 12, out_r.position.y + 84, bw * grounded, 15.0), Palette.EMERALD, true)

	Palette.draw_text(_canvas, Palette.font_ui, out_r.position + Vector2(12, 118), "临床幻觉风险：%.0f%%" % (risk * 100.0), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.CORAL)
	_canvas.draw_rect(Rect2(out_r.position.x + 12, out_r.position.y + 124, bw, 15.0), Color(0.11, 0.15, 0.22, 0.9), true)
	_canvas.draw_rect(Rect2(out_r.position.x + 12, out_r.position.y + 124, bw * risk, 15.0), Palette.CORAL, true)
