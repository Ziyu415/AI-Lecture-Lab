shader_type spatial;
render_mode cull_disabled, specular_schlick_ggx;

varying vec3 v_local_pos;
varying float v_height;

uniform float max_height = 2.6;
uniform float grid_spacing = 0.5;
uniform float contour_spacing = 0.28;

// Dark, low-glare slate/navy/plum elevation ramp so bright neon trails pop sharply
vec3 dark_height_palette(float t) {
	t = clamp(t, 0.0, 1.0);
	vec3 c0 = vec3(0.032, 0.085, 0.110); // Deep dark teal basin
	vec3 c1 = vec3(0.055, 0.095, 0.175); // Deep slate navy
	vec3 c2 = vec3(0.105, 0.098, 0.215); // Muted dark indigo
	vec3 c3 = vec3(0.185, 0.115, 0.205); // Dark plum ridge
	vec3 c4 = vec3(0.245, 0.105, 0.155); // Deep crimson-slate peak
	if (t < 0.25) return mix(c0, c1, t / 0.25);
	if (t < 0.55) return mix(c1, c2, (t - 0.25) / 0.30);
	if (t < 0.80) return mix(c2, c3, (t - 0.55) / 0.25);
	return mix(c3, c4, (t - 0.80) / 0.20);
}

void vertex() {
	v_local_pos = VERTEX;
	v_height = VERTEX.y;
}

void fragment() {
	float h_norm = clamp(v_height / max(max_height, 0.01), 0.0, 1.0);
	vec3 base_col = dark_height_palette(h_norm);

	// Subtle parameter grid lines
	vec2 gp = abs(fract(v_local_pos.xz / grid_spacing - 0.5) - 0.5) / max(fwidth(v_local_pos.xz / grid_spacing), vec2(0.001));
	float grid_line = 1.0 - min(min(gp.x, gp.y), 1.0);

	// Delicate iso-loss contour lines (low brightness, crisp depth cues)
	float cp = abs(fract(v_height / contour_spacing - 0.5) - 0.5) / max(fwidth(v_height / contour_spacing), 0.001);
	float contour_line = 1.0 - min(cp, 1.0);

	vec3 surface_col = base_col;
	surface_col = mix(surface_col, base_col + vec3(0.05, 0.07, 0.11), grid_line * 0.42);
	surface_col = mix(surface_col, vec3(0.32, 0.44, 0.62), contour_line * 0.48);

	ALBEDO = surface_col;
	ROUGHNESS = 0.72;
	METALLIC = 0.05;
	// Keep emission well below bloom threshold so ONLY trails & orbs glow!
	EMISSION = base_col * 0.18 + vec3(0.14, 0.22, 0.34) * contour_line * 0.32;
	ALPHA = 0.96;
}
