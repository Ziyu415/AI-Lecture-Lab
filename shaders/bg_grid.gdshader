shader_type canvas_item;

uniform vec4 bg_center : source_color = vec4(0.055, 0.075, 0.125, 1.0);
uniform vec4 bg_edge : source_color = vec4(0.028, 0.039, 0.070, 1.0);
uniform vec4 grid_minor : source_color = vec4(0.16, 0.24, 0.38, 0.20);
uniform vec4 grid_major : source_color = vec4(0.24, 0.38, 0.58, 0.32);
uniform float cell_size = 44.0;

void fragment() {
	vec2 px = FRAGCOORD.xy;
	vec2 uv = UV;
	float dist = length((uv - vec2(0.5)) * vec2(1.35, 1.0));
	vec4 col = mix(bg_center, bg_edge, clamp(dist * 1.15, 0.0, 1.0));

	vec2 g_minor = abs(fract(px / cell_size - 0.5) - 0.5) / max(fwidth(px / cell_size), vec2(0.001));
	float l_minor = 1.0 - min(min(g_minor.x, g_minor.y), 1.0);

	vec2 g_major = abs(fract(px / (cell_size * 4.0) - 0.5) - 0.5) / max(fwidth(px / (cell_size * 4.0)), vec2(0.001));
	float l_major = 1.0 - min(min(g_major.x, g_major.y), 1.0);

	col = mix(col, vec4(grid_minor.rgb, 1.0), l_minor * grid_minor.a);
	col = mix(col, vec4(grid_major.rgb, 1.0), l_major * grid_major.a);
	COLOR = col;
}
