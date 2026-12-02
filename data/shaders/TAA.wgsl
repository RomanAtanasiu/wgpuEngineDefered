#include mesh_includes.wgsl
#include tonemappers.wgsl

struct OptionsTAA{

    depth_rejection_threshold: f32, 
    booleans: u32,
/*
    clipping: bool,
    clamping: bool,
    velocity_rejection_mix: bool,
    gaussian_blur_outside_screen: bool,

    catmull_interpolation: bool,
    linear_interpolation: bool,*/
};


@group(0) @binding(0) var in_texture: texture_2d<f32>;//light buffer+post-processing effects

@group(1) @binding(0) var accumulation_buffer: texture_2d<f32>;
@group(1) @binding(1) var gbuffer_normal_velocity: texture_2d<f32>;
@group(1) @binding(2) var prev_velocity_buffer: texture_2d<f32>;
//@group(2) @binding(0) var bilinear_sampler: sampler;

@group(1) @binding(3) var actual_depth_buffer: texture_depth_2d;
@group(1) @binding(4) var prev_depth_buffer: texture_depth_2d;

@group(2) @binding(0) var bilinear_sampler: sampler;
//@group(2) @binding(1) var depth_sampler: sampler;

@group(3) @binding(0) var <uniform> options: OptionsTAA;

struct DefferedVertexOut {
    @builtin(position)  position: vec4f,
    @location(0) uv: vec2f,
};

@vertex
fn vs_main(in: VertexInput) -> DefferedVertexOut {
    var out: DefferedVertexOut;
    out.position = vec4f(in.position, 1.0);
    out.uv = in.uv;
    return out;
}

struct FragmentOutput {
    @location(0) color: vec4f
}


// The following code is licensed under the MIT license: https://gist.github.com/TheRealMJP/bc503b0b87b643d3505d41eab8b332ae
fn SampleTextureCatmullRom(
    tex: texture_2d<f32>,
    linearSampler: sampler,
    uv: vec2<f32>,
    texSize: vec2<f32>
) -> vec4<f32> {

    // Calculate the sample position in texel coordinates.
    let samplePos = uv * texSize;

    // Get the center of the starting texel.
    let texPos1 = floor(samplePos - vec2<f32>(0.5)) + vec2<f32>(0.5);

    // Fractional offset from the starting texel.
    let f = samplePos - texPos1;

    // Compute Catmull-Rom weights.
    let w0 = f * (
        vec2<f32>(-0.5) + f * (
            vec2<f32>(1.0) - 0.5 * f
        )
    );

    let w1 = vec2<f32>(1.0) + f * f * (
        vec2<f32>(-2.5) + 1.5 * f
    );

    let w2 = f * (
        vec2<f32>(0.5) + f * (
            vec2<f32>(2.0) - 1.5 * f
        )
    );

    let w3 = f * f * (
        vec2<f32>(-0.5) + 0.5 * f
    );

    // Combine the middle two weights.
    let w12 = w1 + w2;
    let offset12 = w2 / w12;

    // Calculate sampling positions.
    let texPos0 = texPos1 - vec2<f32>(1.0);
    let texPos3 = texPos1 + vec2<f32>(2.0);
    let texPos12 = texPos1 + offset12;

    // Convert texel coordinates to UV coordinates.
    let uv0 = texPos0 / texSize;
    let uv3 = texPos3 / texSize;
    let uv12 = texPos12 / texSize;

    // Perform the 9 texture samples.
    var result = vec4<f32>(0.0);

    result += textureSampleLevel(
        tex, linearSampler, vec2<f32>(uv0.x, uv0.y), 0.0
    ) * w0.x * w0.y;

    result += textureSampleLevel(
        tex, linearSampler, vec2<f32>(uv12.x, uv0.y), 0.0
    ) * w12.x * w0.y;

    result += textureSampleLevel(
        tex, linearSampler, vec2<f32>(uv3.x, uv0.y), 0.0
    ) * w3.x * w0.y;

    result += textureSampleLevel(
        tex, linearSampler, vec2<f32>(uv0.x, uv12.y), 0.0
    ) * w0.x * w12.y;

    result += textureSampleLevel(
        tex, linearSampler, vec2<f32>(uv12.x, uv12.y), 0.0
    ) * w12.x * w12.y;

    result += textureSampleLevel(
        tex, linearSampler, vec2<f32>(uv3.x, uv12.y), 0.0
    ) * w3.x * w12.y;

    result += textureSampleLevel(
        tex, linearSampler, vec2<f32>(uv0.x, uv3.y), 0.0
    ) * w0.x * w3.y;

    result += textureSampleLevel(
        tex, linearSampler, vec2<f32>(uv12.x, uv3.y), 0.0
    ) * w12.x * w3.y;

    result += textureSampleLevel(
        tex, linearSampler, vec2<f32>(uv3.x, uv3.y), 0.0
    ) * w3.x * w3.y;

    return result;
}

fn sample_with_options(texture: texture_2d<f32>, sampler: sampler, uv: vec2f) -> vec4f {
    if (has_flag(1u << 4u)) {
        return SampleTextureCatmullRom(texture, sampler, uv, vec2f(textureDimensions(texture)));
    
    } else if(has_flag(1u << 5u)){
        return textureSample(texture, bilinear_sampler, uv);
    } //else
    let screen_dims = textureDimensions(texture);
    let pixel = vec2<i32>(uv * vec2<f32>(screen_dims));
    return textureLoad(texture, pixel, 0);
    
}



//takes the aabb, the point, the motion-vector and returns the clipped point all in uv space
//from playdead https://github.com/playdeadgames/publications/blob/master/INSIDE/GDC2016_Temporal_Reprojection_AA_INSIDE.pdf
fn clip_aabb(q: vec3f,aabb_min: vec3f,aabb_max: vec3f) -> vec3f {

    let p_clip = 0.5 * (aabb_max + aabb_min);
    let e_clip = max(
        0.5 * (aabb_max - aabb_min),
        vec3f(0.00001)
    );

    let v_clip = q - p_clip;
    let v_unit = v_clip / e_clip;

    let ma_unit = max(
        abs(v_unit.x),
        max(abs(v_unit.y), abs(v_unit.z))
    );

    if (ma_unit > 1.0) {
        return p_clip + v_clip / ma_unit;
    }

    return q;
}

fn has_flag(flag: u32) -> bool {
    return (options.booleans & flag) != 0u;
}
//next 3 functions are for after tonemapping 
fn linear_to_hdr(color: vec3f) -> vec3f {
    //return tonemap_uncharted(color);
    if(has_flag(1u << 6u)){
        var hdr_color = reinhard(color);
        hdr_color = color;
        let gamma = 2.2f;
        hdr_color = pow(hdr_color, vec3f(1.0f / gamma));

        return hdr_color;
    } else{
        return color;
    }
}

fn hdr_to_linear(color: vec3f) -> vec3f {
    if(has_flag(1u << 6u)){
        let gamma = 2.2f;
        var linear_color = vec3f(0.0);
        linear_color = pow(color, vec3f(gamma));
        linear_color = reinhard_inverse(linear_color);
        return linear_color;
    } else{
        return color;
    }
}

fn adjust_hdr_color(color: vec3f) -> vec4f {
    if(has_flag(1u << 6u)){
        var luminance = dot(color.rgb, vec3f(0.299, 0.587, 0.114));
        var luminanceWeight = 1.0/ (1.0 + luminance);
        return vec4f(color,1.0) * luminanceWeight;
    } else{
        return vec4f(color, 1.0);
    } 
}
//end after tonemapping functions
fn luma_weight(c: vec3f) -> f32 {
    let lumCoeff = vec3(0.299f, 0.587f, 0.114f);
    return max(dot(c, lumCoeff), 0.0001f);
}

@fragment
fn fs_main(in: DefferedVertexOut, @builtin(front_facing) is_front_facing: bool) -> FragmentOutput {
    var out: FragmentOutput;
    let screen_dims = textureDimensions(in_texture);
    let pixel = vec2<i32>(in.uv * vec2<f32>(screen_dims));
    var color_current = textureLoad(in_texture, pixel, 0);
    //let color_current = sample_with_options(in_texture, bilinear_sampler, in.uv);
    //color_current = adjust_hdr_color(color_current.rgb);
//reprojection
    let velocityUV = textureLoad(gbuffer_normal_velocity, pixel, 0).ba;
    //let velocityUV = sample_with_options(gbuffer_normal_velocity, bilinear_sampler, in.uv).ba;
    let prevUV = in.uv - velocityUV;
    let historyInBounds =
        all(prevUV >= vec2f(0.0)) &&
        all(prevUV < vec2f(1.0));
    let prevPixel = vec2<i32>(prevUV * vec2<f32>(screen_dims));
    //let previousColor = textureLoad(accumulation_buffer, prevPixel, 0);
    var previousColor = sample_with_options(accumulation_buffer, bilinear_sampler, prevUV);
    //previousColor = adjust_hdr_color(previousColor.rgb);
//velocity rejection
    //let prev_velocityUV = sample_with_options(prev_velocity_buffer, bilinear_sampler, in.uv).ba;// textureLoad(prev_velocity_buffer, prevPixel, 0).ba;
    let prev_velocityUV = textureLoad(prev_velocity_buffer, prevPixel, 0).ba;

    var velocityLength = length(prev_velocityUV - velocityUV);
    var velocityDisocclusion = saturate((velocityLength - 0.001) * 10.0);

//color clamping

    var minColor = vec3f(9999.0);
    var maxColor = vec3f(-9999.0);

    var blur_color = vec3f(0.0);
    let maxPixel = vec2<i32>(screen_dims) - vec2<i32>(1);


    for(var x = -1; x <= 1; x += 1)
    {
        for(var y = -1; y <= 1; y += 1)
        {
            //sample neighbor pixels for min/max clamping
            //var color = sample_with_options(in_texture, bilinear_sampler, in.uv + vec2f(x,y)*vec2f(screen_dims)); // Sample neighbor
            let neighborPixel = clamp(
                pixel + vec2<i32>(x, y),
                vec2<i32>(0), maxPixel
            );
            
            var color = textureLoad(in_texture, neighborPixel, 0);
           // color = adjust_hdr_color(color.rgb);
            minColor = min(minColor, color.rgb); // Take min and max
            maxColor = max(maxColor, color.rgb); 


            blur_color += color.rgb;  
        }
    }
    blur_color /= 9.0; 
    blur_color = blur_color.rgb;
    var previousColorClampedOrClipped = previousColor;
    if(has_flag(1u << 0u)){
        //clipped
        previousColorClampedOrClipped = vec4f(clip_aabb(previousColor.rgb,minColor,maxColor),1.0);
        previousColorClampedOrClipped = vec4f(previousColorClampedOrClipped.rgb,luma_weight(previousColorClampedOrClipped.rgb));
    }

    else if(has_flag(1u << 1u)){
        previousColorClampedOrClipped = vec4f(clamp(previousColor.rgb, minColor, maxColor),1.0);
        previousColorClampedOrClipped = vec4f(previousColorClampedOrClipped.rgb,luma_weight(previousColorClampedOrClipped.rgb));
    } 
    var blend_factor = 0.1;
    var blend_factor_i = 0;
    var no_disclusion_test = true;



    
//depth rejection
//since depth rejection is an heuristic we use textureLoad instead of textureSample 

        
    if (!historyInBounds) {
        blend_factor = 1.0;
    } 



    if(has_flag(1u << 6u)){ 
        var prev_color_perceptual = reinhard(previousColorClampedOrClipped.rgb);
        var current_color_perceptual = reinhard(color_current.rgb);

		// Reduce flickering
		var lum_color = luma_weight(prev_color_perceptual);
		var lum_history = luma_weight(current_color_perceptual);
		var diff = abs(lum_color - lum_history) / max(lum_color, max(lum_history, 1.001));
		diff = 1.0 - diff;
		diff = diff * diff;
		blend_factor = mix(0.0, blend_factor, diff);
    }
    var accumulation = mix(vec4f(previousColorClampedOrClipped.rgb, 1.0), vec4f(color_current.rgb, 1.0), blend_factor).rgb;
    
    out.color = vec4f(accumulation, 1.0);
    if(has_flag(1u << 2u) && historyInBounds){ //velocity rejection
        //out.color = vec4f(accumulation, 1.0);
        let dv_px = (prev_velocityUV - velocityUV) * vec2f(screen_dims);
        velocityLength = length(dv_px);   // ahora en pixeles
        //velocityDisocclusion = saturate((velocityLength - 0.5) / 9.0);
        
        let pixel_velocity = velocityUV  * vec2f(screen_dims);
        let pixel_prev_velocity = prev_velocityUV  * vec2f(screen_dims);
        let threashold_velocity = 2.5;
        let disocclusion = length(pixel_prev_velocity - pixel_velocity) -threashold_velocity;
        velocityDisocclusion = saturate(disocclusion*1.0);


        accumulation = mix(accumulation, blur_color.rgb, velocityDisocclusion);
    }


    let actual_depth = textureLoad(actual_depth_buffer, pixel, 0);
    let prev_depth =  textureLoad(prev_depth_buffer, prevPixel, 0);
    if(has_flag(1u << 7u) && historyInBounds){ //depth rejection
        if(abs(actual_depth-prev_depth) > options.depth_rejection_threshold){
            accumulation = mix(accumulation, blur_color.rgb, abs(actual_depth-prev_depth)/1000.0);
        }
    
    }
    out.color = vec4f(vec3f(accumulation), 1.0);
  


    return out;
}