extends LabBase
## Lab 4.1: BPE Subword Tokenization & Clinical Word Embedding Space
## Mode 0: Step-by-step Byte-Pair Encoding merges on clinical corpus + efficiency comparison
## Mode 1: Interactive 2D clinical semantic embedding space with vector arithmetic & cosine similarity

enum Mode { BPE, EMBEDDING }

const CORPUS_RAW: Array = [
	"pneumonia",
	"pneumothorax",
	"pulmonary",
	"pneumonitis",
	"cardiopulmonary",
]

const TERM_COMPARE: Array = [
	{"label": "日常英文", "text": "patient has fever", "tokens": ["patient", " has", " fever"], "col": Palette.EMERALD},
	{"label": "医学长词", "text": "pneumothorax", "tokens": ["p", "neum", "oth", "orax"], "col": Palette.GOLD},
	{"label": "中文临床", "text": "左肺磨玻璃结节", "tokens": ["左", "肺", "磨", "玻", "璃", "结", "节"], "col": Palette.CORAL},
]

const EMB_WORDS: Array = [
	{"word": "肺部",   "pos": Vector2(-0.62,  0.58), "group": "器官", "col": Palette.CYAN},
	{"word": "心脏",   "pos": Vector2(-0.58, -0.42), "group": "器官", "col": Palette.CYAN},
	{"word": "肝脏",   "pos": Vector2(-0.18,  0.72), "group": "器官", "col": Palette.CYAN},
	{"word": "肾脏",   "pos": Vector2(-0.14, -0.56), "group": "器官", "col": Palette.CYAN},
	{"word": "肺炎",   "pos": Vector2( 0.42,  0.56), "group": "疾病", "col": Palette.CORAL},
	{"word": "心肌炎", "pos": Vector2( 0.46, -0.44), "group": "疾病", "col": Palette.CORAL},
	{"word": "肝炎",   "pos": Vector2( 0.84,  0.70), "group": "疾病", "col": Palette.CORAL},
	{"word": "肾炎",   "pos": Vector2( 0.88, -0.58), "group": "疾病", "col": Palette.CORAL},
	{"word": "胸片CT", "pos": Vector2(-0.08,  0.16), "group": "检查", "col": Palette.EMERALD},
	{"word": "心电图", "pos": Vector2(-0.05, -0.14), "group": "检查", "col": Palette.EMERALD},
]

const ANALOGIES: Array = [
	{"a": 4, "b": 0, "c": 1, "target": 5, "desc": "肺炎 - 肺部 + 心脏 ≈ 心肌炎"},
	{"a": 4, "b": 0, "c": 2, "target": 6, "desc": "肺炎 - 肺部 + 肝脏 ≈ 肝炎"},
	{"a": 6, "b": 2, "c": 3, "target": 7, "desc": "肝炎 - 肝脏 + 肾脏 ≈ 肾炎"},
]

var _mode: int = Mode.BPE
var _bpe_step: int = 0
var _bpe_max_steps: int = 12
var _bpe_words: Array = []       # Array of Array[String]
var _bpe_merges: Array = []      # History of [pair_a, pair_b, count]
var _next_pair: Array = []       # [a, b, count]
var _init_token_count: int = 0

var _analogy_idx: int = 0
var _selected_word: int = 4
var _pulse: float = 0.0
var _word_screen_pos: Array = []

var _auto_demo := false
var _auto_timer := 0.0

var _canvas: Control
var _mode_opt: OptionButton
var _analogy_opt: OptionButton
var _analogy_box: Control
var _auto_btn: Button
var _status_lbl: Label


func get_lab_id() -> String:
	return "lab_17"


func get_lab_title() -> String:
	return "4.1 BPE 分词与词向量空间 · 子词压缩与语义几何"


func _ready() -> void:
	_reset_bpe()
	_build_ui()
	_update_formula()
	_update_status()


func _reset_bpe() -> void:
	_bpe_step = 0
	_bpe_words.clear()
	_bpe_merges.clear()
	_init_token_count = 0
	for w_v in CORPUS_RAW:
		var w: String = str(w_v)
		var chars: Array = []
		for i in range(w.length()):
			chars.append(w.substr(i, 1))
		_init_token_count += chars.size()
		_bpe_words.append(chars)
	_next_pair = _find_top_pair()


func _find_top_pair() -> Array:
	var counts: Dictionary = {}
	for tokens_v in _bpe_words:
		var tokens: Array = tokens_v
		for i in range(tokens.size() - 1):
			var key := str(tokens[i]) + "\u0001" + str(tokens[i + 1])
			counts[key] = int(counts.get(key, 0)) + 1
	var best_key := ""
	var best_cnt := 1
	for k in counts.keys():
		var c: int = int(counts[k])
		if c > best_cnt:
			best_cnt = c
			best_key = str(k)
	if best_key.is_empty():
		return []
	var parts := best_key.split("\u0001")
	return [parts[0], parts[1], best_cnt]


func _apply_one_bpe_merge() -> bool:
	if _bpe_step >= _bpe_max_steps or _next_pair.is_empty():
		return false
	var pa: String = str(_next_pair[0])
	var pb: String = str(_next_pair[1])
	var cnt: int = int(_next_pair[2])
	var merged := pa + pb
	for w_idx in range(_bpe_words.size()):
		var old_t: Array = _bpe_words[w_idx]
		var new_t: Array = []
		var i := 0
		while i < old_t.size():
			if i + 1 < old_t.size() and str(old_t[i]) == pa and str(old_t[i + 1]) == pb:
				new_t.append(merged)
				i += 2
			else:
				new_t.append(old_t[i])
				i += 1
		_bpe_words[w_idx] = new_t
	_bpe_merges.append([pa, pb, cnt])
	_bpe_step += 1
	_next_pair = _find_top_pair()
	return true


func _current_token_count() -> int:
	var total := 0
	for tokens_v in _bpe_words:
		total += (tokens_v as Array).size()
	return total


func _cosine_sim(a: Vector2, b: Vector2) -> float:
	var denom := a.length() * b.length()
	if denom < 1e-6:
		return 0.0
	return a.dot(b) / denom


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
		"词元化与嵌入模式",
		Palette.CYAN,
		"语言如何进入神经网络？",
		"模型不认识汉字或字母，必须先经 BPE 切分为 Token ID，再查表映射为连续几何向量。",
		"[b][color=#38BDF8]第一步：BPE 子词分词[/color][/b]\n" +
		"从单字符起步，每轮统计语料中[b]出现最频繁的相邻字符对[/b]并合并成新词元。高频医学词根（如 pneumo-、pulmon-）会被整体记住，而罕见术语自动拆成词根组合，永不报 OOV 未知词。\n\n" +
		"[b][color=#34D399]第二步：Embedding 语义几何[/color][/b]\n" +
		"每个 Token ID 通过查表矩阵 E 映射为高维向量。训练完成后，语义关系会涌现为平行向量位移（例如 肺炎 - 肺部 ≈ 心肌炎 - 心脏）。"
	))

	_mode_opt = Palette.make_option_button()
	_mode_opt.add_item("① BPE 子词合并过程", Mode.BPE)
	_mode_opt.add_item("② 临床词向量语义空间", Mode.EMBEDDING)
	_mode_opt.selected = _mode
	_mode_opt.item_selected.connect(func(idx: int) -> void:
		_mode = idx
		_analogy_box.visible = (_mode == Mode.EMBEDDING)
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	col.add_child(_mode_opt)

	_analogy_box = VBoxContainer.new()
	_analogy_box.add_theme_constant_override("separation", 6)
	_analogy_box.visible = false
	col.add_child(_analogy_box)

	_analogy_box.add_child(Palette.make_section_header(
		"临床语义类比向量",
		Palette.GOLD,
		"词向量算术直觉",
		"平行四边形定律：不同器官指向各自炎症的向量方向几乎完全平行。",
		"[b][color=#FBBF24]为什么向量能做加减法？[/color][/b]\n" +
		"在自监督语言建模中，「肺部→肺炎」与「心脏→心肌炎」共享高度相似的上下文分布，因此模型把「炎症」学成了一个统一的方向向量 Δv。"
	))

	_analogy_opt = Palette.make_option_button()
	for i in range(ANALOGIES.size()):
		_analogy_opt.add_item(str(ANALOGIES[i]["desc"]), i)
	_analogy_opt.selected = _analogy_idx
	_analogy_opt.item_selected.connect(func(idx: int) -> void:
		_analogy_idx = idx
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	_analogy_box.add_child(_analogy_opt)

	var btn_row := HBoxContainer.new()
	btn_row.add_theme_constant_override("separation", 6)
	col.add_child(btn_row)

	var step_btn := Button.new()
	step_btn.text = "执行一步"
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


func _process(delta: float) -> void:
	_pulse += delta * 2.4
	if _auto_demo:
		_auto_timer += delta
		var interval := 0.95 if _mode == Mode.BPE else 1.8
		if _auto_timer >= interval:
			_auto_timer = 0.0
			step_forward()
	_canvas.queue_redraw()


func step_forward() -> void:
	if _mode == Mode.BPE:
		if not _apply_one_bpe_merge():
			_reset_bpe()
		pulse_symbol("pair", 0.55)
	else:
		_analogy_idx = (_analogy_idx + 1) % ANALOGIES.size()
		_analogy_opt.selected = _analogy_idx
		pulse_symbol("cos", 0.55)
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func reset_lab() -> void:
	_auto_demo = false
	_auto_btn.set_pressed_no_signal(false)
	_auto_btn.text = "▶ 自动演示"
	_reset_bpe()
	_analogy_idx = 0
	_analogy_opt.selected = 0
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func _update_status() -> void:
	if _mode == Mode.BPE:
		var cur_n := _current_token_count()
		var ratio := float(_init_token_count) / float(maxi(cur_n, 1))
		var nxt := "无更多高频对" if _next_pair.is_empty() else "'%s' + '%s'（频次 %d）" % [_next_pair[0], _next_pair[1], _next_pair[2]]
		_status_lbl.text = "BPE 合并轮次：%d / %d\n当前总词元数：%d（初始 %d，压缩 %.2f×）\n下一待合并最高频对：%s" % [
			_bpe_step, _bpe_max_steps, cur_n, _init_token_count, ratio, nxt
		]
	else:
		var an: Dictionary = ANALOGIES[_analogy_idx]
		var va: Vector2 = EMB_WORDS[int(an["a"])]["pos"]
		var vb: Vector2 = EMB_WORDS[int(an["b"])]["pos"]
		var vc: Vector2 = EMB_WORDS[int(an["c"])]["pos"]
		var vt: Vector2 = EMB_WORDS[int(an["target"])]["pos"]
		var v_pred := va - vb + vc
		var sim := _cosine_sim(v_pred, vt)
		_status_lbl.text = "当前类比：%s\n预测向量与目标余弦相似度：%.4f\n点击画布上任意临床词可查看与目标词相似度。" % [
			an["desc"], sim
		]


func _update_formula() -> void:
	if _mode == Mode.BPE:
		var cur_n := _current_token_count()
		var tokens: Array = [
			{"key": "pair", "text": "(a*, b*) = argmax freq(a, b),   ", "color": Palette.HEX_GOLD},
			{"key": "vocab", "text": "V_{t+1} = V_t ∪ {a*b*},   ", "color": Palette.HEX_CYAN},
			{"key": "emb", "text": "x_i = E[id_i] ∈ R^d", "color": Palette.HEX_EMERALD},
		]
		var pair_s := "DONE" if _next_pair.is_empty() else "(%s, %s) freq=%d" % [_next_pair[0], _next_pair[1], _next_pair[2]]
		var sub := "Step = %d  |  Tokens = %d -> %d (%.2fx)  |  Next top pair = %s" % [
			_bpe_step, _init_token_count, cur_n, float(_init_token_count) / float(maxi(cur_n, 1)), pair_s
		]
		var detail := "[b][color=#38BDF8]一、BPE 压缩原理[/color][/b]\n" + \
			"每一步寻找全局出现次数最多的相邻符号对 (a*, b*)，合成为新词元加入词表 V。\n\n" + \
			"[b][color=#FBBF24]二、为什么医学大模型需要扩充领域词表？[/color][/b]\n" + \
			"通用英文词表在面对生僻医学术语或中文病历时，常把 1 个词切碎成 4~7 个 Token，不仅白白消耗上下文窗口，还削弱语义完整性。"
		emit_formula("BPE · 贪心字节对合并", tokens, sub, "", "迭代合并最高频相邻子词，在词表大小与序列长度间取得最优平衡。", detail)
	else:
		var an: Dictionary = ANALOGIES[_analogy_idx]
		var va: Vector2 = EMB_WORDS[int(an["a"])]["pos"]
		var vb: Vector2 = EMB_WORDS[int(an["b"])]["pos"]
		var vc: Vector2 = EMB_WORDS[int(an["c"])]["pos"]
		var vt: Vector2 = EMB_WORDS[int(an["target"])]["pos"]
		var v_pred := va - vb + vc
		var sim := _cosine_sim(v_pred, vt)
		var tokens: Array = [
			{"key": "vec", "text": "v_pred = v_a - v_b + v_c,    ", "color": Palette.HEX_CYAN},
			{"key": "cos", "text": "cos(u, v) = (u · v) / (||u|| · ||v||)", "color": Palette.HEX_GOLD},
		]
		var sub := "v_pred = (%.2f, %.2f)  |  v_target = (%.2f, %.2f)  |  cos_sim = %.4f" % [
			v_pred.x, v_pred.y, vt.x, vt.y, sim
		]
		var detail := "[b][color=#38BDF8]词向量的几何意义[/color][/b]\n" + \
			"余弦相似度衡量两个向量夹角的余弦值，范围 [-1, 1]：越接近 1 代表语义越相近。\n" + \
			"在大模型词向量空间中，解剖器官与对应病变之间呈现近似平行的线性关系。"
		emit_formula("Embedding · 余弦相似度与向量算术", tokens, sub, "", "把离散词语映射进连续几何空间，语义关系等价于向量方向。", detail)


func _on_canvas_input(event: InputEvent) -> void:
	if event is InputEventMouseButton and event.pressed and event.button_index == MOUSE_BUTTON_LEFT:
		var mb := event as InputEventMouseButton
		if _mode == Mode.EMBEDDING:
			var best_i := -1
			var best_d := 26.0
			for i in range(_word_screen_pos.size()):
				var d: float = (mb.position - (_word_screen_pos[i] as Vector2)).length()
				if d < best_d:
					best_d = d
					best_i = i
			if best_i >= 0:
				_selected_word = best_i
				_canvas.queue_redraw()
				return
		step_forward()


func _on_canvas_draw() -> void:
	var sz := _canvas.size
	if sz.x < 40 or sz.y < 40:
		return
	if _mode == Mode.BPE:
		_draw_bpe(sz)
	else:
		_draw_embedding(sz)


func _draw_bpe(sz: Vector2) -> void:
	var pad := 16.0
	var split_x := sz.x * 0.62

	Palette.draw_text(_canvas, Palette.font_bold, Vector2(pad, 24.0), "① 医学英文语料 BPE 实时子词合并（金色闪烁 = 下一步合并对）", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.CYAN)

	var pa := str(_next_pair[0]) if not _next_pair.is_empty() else ""
	var pb := str(_next_pair[1]) if not _next_pair.is_empty() else ""

	var start_y := 46.0
	var row_h := 46.0
	for w_idx in range(_bpe_words.size()):
		var tokens: Array = _bpe_words[w_idx]
		var ry := start_y + float(w_idx) * row_h
		var x := pad
		for i in range(tokens.size()):
			var tok: String = str(tokens[i])
			var is_pair_left := (not pa.is_empty() and i + 1 < tokens.size() and tok == pa and str(tokens[i + 1]) == pb)
			var is_pair_right := (not pa.is_empty() and i > 0 and str(tokens[i - 1]) == pa and tok == pb)
			var is_merged := tok.length() > 1
			var tw := maxf(24.0, float(tok.length()) * 11.0 + 14.0)
			var r := Rect2(x, ry, tw, 30.0)
			var fill := Color(0.42, 0.30, 0.08, 0.95) if (is_pair_left or is_pair_right) else (Color(0.10, 0.28, 0.40, 0.94) if is_merged else Color(0.09, 0.12, 0.20, 0.90))
			var border := Palette.GOLD if (is_pair_left or is_pair_right) else (Palette.CYAN if is_merged else Palette.PANEL_BORDER)
			_canvas.draw_rect(r, fill, true)
			_canvas.draw_rect(r, border, false, 1.8 if (is_pair_left or is_pair_right) else 1.2)
			Palette.draw_text(_canvas, Palette.font_math, r.position + Vector2(6, 20), tok, HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color.WHITE)
			x += tw + (2.0 if is_pair_left else 6.0)
		Palette.draw_text(_canvas, Palette.font_math, Vector2(split_x - 74.0, ry + 20), "%d toks" % tokens.size(), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_MUTED)

	# Bottom left: Medical vs General Tokenization Cost Comparison
	var cmp_y := start_y + float(_bpe_words.size()) * row_h + 16.0
	var cmp_r := Rect2(pad, cmp_y, split_x - pad * 2.0, maxf(120.0, sz.y - cmp_y - 14.0))
	_canvas.draw_rect(cmp_r, Color(0.06, 0.09, 0.16, 0.92), true)
	_canvas.draw_rect(cmp_r, Palette.PANEL_BORDER, false, 1.4)
	Palette.draw_text(_canvas, Palette.font_bold, cmp_r.position + Vector2(12, 22), "② 通用词表下的临床分词代价对比（罕见术语被切碎）", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.GOLD)

	for idx in range(TERM_COMPARE.size()):
		var item: Dictionary = TERM_COMPARE[idx]
		var iy := cmp_r.position.y + 38.0 + float(idx) * 32.0
		var col: Color = item["col"]
		Palette.draw_text(_canvas, Palette.font_bold, Vector2(cmp_r.position.x + 12, iy + 16), str(item["label"]), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, col)
		var bx := cmp_r.position.x + 76.0
		var toks: Array = item["tokens"]
		for t_v in toks:
			var ts: String = str(t_v)
			var bw := maxf(24.0, float(ts.length()) * 11.5 + 12.0)
			var br := Rect2(bx, iy, bw, 22.0)
			_canvas.draw_rect(br, Color(col.r * 0.25, col.g * 0.25, col.b * 0.25, 0.92), true)
			_canvas.draw_rect(br, col, false, 1.2)
			Palette.draw_text(_canvas, Palette.font_ui, br.position + Vector2(5, 16), ts, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color.WHITE)
			bx += bw + 4.0
		Palette.draw_text(_canvas, Palette.font_math, Vector2(cmp_r.position.x + cmp_r.size.x - 68.0, iy + 16), "%d tok" % toks.size(), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, col)

	# Divider
	_canvas.draw_line(Vector2(split_x, 12.0), Vector2(split_x, sz.y - 12.0), Palette.PANEL_BORDER, 1.2)

	# Right panel: Merge Rules Table
	var rx := split_x + 14.0
	var rw := sz.x - rx - pad
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(rx, 24.0), "③ 学到的合并词表（Merge Rules）", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.EMERALD)

	var tbl_r := Rect2(rx, 40.0, rw, sz.y - 54.0)
	_canvas.draw_rect(tbl_r, Color(0.06, 0.09, 0.16, 0.92), true)
	_canvas.draw_rect(tbl_r, Palette.PANEL_BORDER, false, 1.4)

	if _bpe_merges.is_empty():
		Palette.draw_text(_canvas, Palette.font_ui, tbl_r.position + Vector2(14, 34), "尚未合并：当前全为单字母。", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.TEXT_MUTED)
		Palette.draw_text(_canvas, Palette.font_ui, tbl_r.position + Vector2(14, 58), "按 Space 或「执行一步」开始合并！", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CYAN)
	else:
		for i in range(_bpe_merges.size()):
			var m: Array = _bpe_merges[i]
			var my := tbl_r.position.y + 24.0 + float(i) * 26.0
			if my > tbl_r.position.y + tbl_r.size.y - 12.0:
				break
			var is_last := (i == _bpe_merges.size() - 1)
			if is_last:
				_canvas.draw_rect(Rect2(tbl_r.position.x + 6, my - 15, rw - 12, 22.0), Color(0.10, 0.30, 0.24, 0.65), true)
			var line_txt := "#%02d  '%s' + '%s'  ->  '%s%s'  (×%d)" % [i + 1, m[0], m[1], m[0], m[1], m[2]]
			Palette.draw_text(_canvas, Palette.font_math, Vector2(tbl_r.position.x + 12, my), line_txt, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.EMERALD if is_last else Palette.TEXT_MAIN)


func _draw_embedding(sz: Vector2) -> void:
	var pad := 24.0
	var cx := sz.x * 0.50
	var cy := sz.y * 0.52
	var rx := (sz.x - pad * 4.0) * 0.44
	var ry := (sz.y - pad * 4.0) * 0.42

	Palette.draw_text(_canvas, Palette.font_bold, Vector2(16.0, 24.0), "临床语义向量空间（平行向量 = 统一病理关系「器官 → 炎症」）", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.CYAN)

	# Coordinate axes
	_canvas.draw_line(Vector2(pad, cy), Vector2(sz.x - pad, cy), Palette.AXIS_COLOR, 1.2)
	_canvas.draw_line(Vector2(cx, 38.0), Vector2(cx, sz.y - pad), Palette.AXIS_COLOR, 1.2)
	Palette.draw_text(_canvas, Palette.font_math, Vector2(sz.x - 108.0, cy - 8.0), "Dim 1 (病理)", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_MUTED)
	Palette.draw_text(_canvas, Palette.font_math, Vector2(cx + 8.0, 50.0), "Dim 2 (解剖系统)", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_MUTED)

	var to_screen := func(p: Vector2) -> Vector2:
		return Vector2(cx + p.x * rx, cy - p.y * ry)

	# Draw analogy parallelogram
	var an: Dictionary = ANALOGIES[_analogy_idx]
	var pa: Vector2 = to_screen.call(EMB_WORDS[int(an["a"])]["pos"])
	var pb: Vector2 = to_screen.call(EMB_WORDS[int(an["b"])]["pos"])
	var pc: Vector2 = to_screen.call(EMB_WORDS[int(an["c"])]["pos"])
	var pt: Vector2 = to_screen.call(EMB_WORDS[int(an["target"])]["pos"])
	var p_pred: Vector2 = to_screen.call((EMB_WORDS[int(an["a"])]["pos"] as Vector2) - (EMB_WORDS[int(an["b"])]["pos"] as Vector2) + (EMB_WORDS[int(an["c"])]["pos"] as Vector2))

	Palette.draw_glow_arrow(_canvas, pb, pa, Palette.GOLD, 2.4)
	Palette.draw_glow_arrow(_canvas, pc, p_pred, Palette.EMERALD, 2.4)
	_canvas.draw_line(pb, pc, Color(Palette.VIOLET.r, Palette.VIOLET.g, Palette.VIOLET.b, 0.45), 1.4, true)
	_canvas.draw_line(pa, pt, Color(Palette.VIOLET.r, Palette.VIOLET.g, Palette.VIOLET.b, 0.45), 1.4, true)

	Palette.draw_text(_canvas, Palette.font_bold, pb.lerp(pa, 0.5) + Vector2(-24, -10), "Δv (炎症)", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD)
	Palette.draw_text(_canvas, Palette.font_bold, pc.lerp(p_pred, 0.5) + Vector2(-24, 18), "+Δv 平行平移", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.EMERALD)

	# Draw predicted ghost ring
	var pulse_r := 11.0 + 3.0 * sin(_pulse * 2.0)
	_canvas.draw_arc(p_pred, pulse_r, 0.0, TAU, 24, Palette.EMERALD, 2.0, true)

	# Draw word nodes
	_word_screen_pos.clear()
	for i in range(EMB_WORDS.size()):
		var item: Dictionary = EMB_WORDS[i]
		var sp: Vector2 = to_screen.call(item["pos"])
		_word_screen_pos.append(sp)
		var col: Color = item["col"]
		var is_sel := (i == _selected_word)
		Palette.draw_glow_dot(_canvas, sp, 7.5 if is_sel else 6.0, col)
		Palette.draw_text(_canvas, Palette.font_bold, sp + Vector2(10, 4), str(item["word"]), HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color.WHITE if is_sel else Palette.TEXT_MAIN)

	# Legend bottom left
	Palette.draw_text(_canvas, Palette.font_ui, Vector2(18, sz.y - 14), "青=解剖器官   红=对应炎症   绿=临床检查   |   点击任意词可比较余弦相似度", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_MUTED)
