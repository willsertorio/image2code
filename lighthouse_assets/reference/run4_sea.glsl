float lhHash(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

float lhNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(lhHash(i), lhHash(i + vec2(1.0, 0.0)), u.x),
    mix(lhHash(i + vec2(0.0, 1.0)), lhHash(i + vec2(1.0, 1.0)), u.x),
    u.y
  );
}

vec3 lhToLinear(vec3 c) {
  c = clamp(c, 0.0, 1.0);
  return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c));
}

vec3 lhToSrgb(vec3 c) {
  c = clamp(c, 0.0, 1.0);
  return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));
}

// vec3 lhSky(vec3 d): NOT included. Write a new one that works for every direction (see the brief).


vec3 lhSeaNear(vec3 ro, vec3 dIn) {
  float e = min(dot(dIn, uUp), -0.0015);
  vec3 d = normalize(dIn + uUp * (e - dot(dIn, uUp)));
  float h = max(dot(ro, uUp) - uSeaD, 0.5);
  float dist = h / (-e);
  vec3 p = ro + d * dist;
  vec2 q = vec2(dot(p, uRight), dot(p, uFwd));
  float fp = dist * 0.00055 / (-e);
  float lhNearK = 1.0 - smoothstep(110.0, 260.0, dist);
  vec3 lhNearCol = vec3(0.0);
  vec3 lhFarCol = vec3(0.0);

  if (lhNearK > 0.001) {
    // near water: dark body, short choppy ripples drifting sideways, sparse glints
    float lhB1 = lhNoise(q * vec2(0.55, 0.20) + vec2(0.42, 0.06) * uTime);
    float lhB2 = mix(0.5, lhNoise(q * vec2(1.30, 0.55) + vec2(-0.60, 0.12) * uTime + 17.3), 1.0 - smoothstep(0.35, 0.90, fp * 0.55));
    float lhB3 = mix(0.5, lhNoise(q * vec2(2.60, 1.00) + vec2(0.85, -0.10) * uTime + 41.7), 1.0 - smoothstep(0.35, 0.90, fp * 1.00));
    float lhW = 0.42 * lhB1 + 0.34 * lhB2 + 0.24 * lhB3;
    lhNearCol = mix(vec3(0.090, 0.075, 0.072), vec3(0.165, 0.145, 0.150), smoothstep(0.30, 0.50, lhW));
    lhNearCol = mix(lhNearCol, vec3(0.267, 0.251, 0.267), smoothstep(0.48, 0.62, lhW));
    lhNearCol = mix(lhNearCol, vec3(0.412, 0.380, 0.396), 0.85 * smoothstep(0.63, 0.75, lhW));
  }

  if (lhNearK < 0.999) {
    // far water: dark body, sky reflected only at glancing angles, short broken patches
    vec3 dh = d - uUp * dot(d, uUp);
    vec3 hDir = dot(dh, dh) > 1e-8 ? normalize(dh) : uFwd;
    vec3 lhSkyR = lhSky(normalize(hDir + uUp * (0.06 + 1.2 * (-e))));
    float lhFr = 0.05 + 0.50 * exp(e / 0.035);
    lhFarCol = mix(vec3(0.150, 0.135, 0.150), lhSkyR, lhFr);
    float lhAz = atan(dot(d, uRight), dot(d, uFwd));
    float lhLd = log(max(dist, 1.0));
    float lhT1 = (lhNoise(vec2(lhAz * 34.0 + uTime * 0.020, lhLd * 5.0)) - 0.5) * smoothstep(0.003, 0.012, -e);
    float lhT2 = (lhNoise(vec2(lhAz * 95.0 - uTime * 0.035, lhLd * 13.0 + 7.3)) - 0.5) * smoothstep(0.008, 0.025, -e);
    float lhT3 = (lhNoise(vec2(lhAz * 240.0 + uTime * 0.060, lhLd * 34.0 + 21.9)) - 0.5) * smoothstep(0.025, 0.070, -e);
    lhFarCol *= 1.0 + 0.16 * lhT1 + 0.14 * lhT2 + 0.10 * lhT3;
    lhFarCol = mix(lhFarCol, lhSky(hDir), 0.30 * exp(e / 0.006));
  }

  return mix(lhFarCol, lhNearCol, lhNearK);
}

vec2 lhGw(vec2 lhQ, float lhAng, float lhL, float lhA, float lhPh, float lhFp) {
  float lhK = 6.2832 / lhL;
  float lhW = sqrt(9.81 * lhK);
  vec2 lhDr = vec2(cos(lhAng), sin(lhAng));
  float lhGrp = 1.8 * smoothstep(0.30, 0.80, lhNoise(vec2(lhQ.x / (0.45 * lhL), lhQ.y / (2.6 * lhL)) + lhPh * 7.0));
  float lhWarp = 4.0 * lhNoise(vec2(lhQ.x / (0.6 * lhL), lhQ.y / (3.0 * lhL)) + lhPh * 3.0 + 11.0);
  return lhDr * lhK * lhA * lhGrp * cos(lhK * dot(lhDr, lhQ) - lhW * uTime + lhPh + lhWarp) * (1.0 - smoothstep(0.15, 0.45, lhFp / lhL));
}

vec3 lhSeaOpen(vec3 ro, vec3 dIn) {
  float e = min(dot(dIn, uUp), -0.0015);
  vec3 d = normalize(dIn + uUp * (e - dot(dIn, uUp)));
  float h = max(dot(ro, uUp) - uSeaD, 0.5);
  float dist = h / (-e);
  vec3 p = ro + d * dist;
  vec2 q = vec2(dot(p, uRight), dot(p, uFwd));
  float fp = dist * 0.00055 / (-e);

  float lhA0 = atan(-0.50, -0.85);
  vec2 lhSl =
      lhGw(q, lhA0 - 0.55, 40.0, 0.22, 0.0, fp)
    + lhGw(q, lhA0 + 0.42, 27.0, 0.15, 1.7, fp)
    + lhGw(q, lhA0 - 0.25, 17.0, 0.10, 3.9, fp)
    + lhGw(q, lhA0 + 0.55, 11.0, 0.065, 5.2, fp)
    + lhGw(q, lhA0 - 0.38, 7.0, 0.045, 2.4, fp)
    + lhGw(q, lhA0 + 0.18, 4.5, 0.030, 0.8, fp)
    + lhGw(q, lhA0, 3.0, 0.020, 4.6, fp);
  lhSl *= exp(-dist / 1500.0);
  vec3 lhN = normalize(uUp - uRight * lhSl.x - uFwd * lhSl.y);
  float lhTilt = -(lhSl.x * dot(d, uRight) + lhSl.y * dot(d, uFwd));
  float lhCn = max(dot(lhN, -d), 0.0);
  float lhF = (0.02 + 0.98 * pow(1.0 - min(lhCn + 0.10, 1.0), 5.0)) * 0.45;
  vec3 lhR = reflect(d, lhN);
  if (dot(lhR, uUp) < 0.02) {
    lhR = normalize(lhR + uUp * (0.02 - dot(lhR, uUp)));
  }
  vec3 lhRefl = lhToLinear(mix(lhSky(normalize(lhR + uUp * 0.20)), vec3(0.62, 0.60, 0.70), 0.45));
  vec3 lhBody = lhToLinear(mix(vec3(0.125, 0.110, 0.120), vec3(0.250, 0.238, 0.265), smoothstep(-0.08, 0.10, lhTilt)));
  vec3 lhCol = mix(lhBody, lhRefl, lhF);
  float lhPatch = 0.62 + 0.50 * lhNoise(vec2(q.x / 48.0, q.y / 300.0) + uTime * 0.010) + 0.26 * lhNoise(vec2(q.x / 17.0, q.y / 105.0) + 31.0 - uTime * 0.016);
  lhCol *= mix(1.0, lhPatch, 1.0 - smoothstep(600.0, 1400.0, dist));
  float lhAzs = atan(dot(d, uRight), dot(d, uFwd));
  float lhLd = log(max(dist, 1.0));
  float lhRow = lhLd * 19.0 + 3.0 * lhNoise(vec2(lhAzs * 9.0 + 5.0, lhLd * 2.0));
  float lhD1 = lhNoise(vec2(lhAzs * 48.0 + uTime * 0.15, lhRow));
  float lhD2 = lhNoise(vec2(lhAzs * 105.0 - uTime * 0.22 + 13.0, lhRow * 1.9 + 7.0));
  float lhGust = smoothstep(0.30, 0.70, lhNoise(vec2(lhAzs * 7.0 + 2.0, lhLd * 3.0 + uTime * 0.004)));
  float lhDv = smoothstep(0.010, 0.022, -e);
  float lhDash = (0.6 * smoothstep(0.58, 0.78, lhD1) + 0.4 * smoothstep(0.60, 0.80, lhD2) * smoothstep(0.020, 0.040, -e)) * (0.35 + 0.65 * lhGust) * lhDv;
  float lhTrough = (1.0 - smoothstep(0.22, 0.42, lhD1)) * (0.35 + 0.65 * lhGust) * lhDv;
  lhCol = mix(lhCol, lhRefl, 0.30 * lhDash);
  lhCol *= 1.0 - 0.22 * lhTrough;
  lhCol += lhToLinear(lhSky(uSunDir)) * 0.06 * pow(max(dot(lhR, uSunDir), 0.0), 24.0);
  vec3 lhDh = d - uUp * dot(d, uUp);
  vec3 lhHDir = dot(lhDh, lhDh) > 1e-8 ? normalize(lhDh) : uFwd;
  lhCol = mix(lhCol, lhToLinear(lhSky(normalize(lhHDir + uUp * 0.004))), 0.35 * exp(e / 0.003));
  return lhToSrgb(lhCol);
}

vec3 lhSea(vec3 ro, vec3 dIn) {
  float lhE = min(dot(dIn, uUp), -0.0015);
  float lhDist = max(dot(ro, uUp) - uSeaD, 0.5) / (-lhE);
  float lhFar = smoothstep(140.0, 320.0, lhDist);
  if (lhFar <= 0.001) return lhSeaNear(ro, dIn);
  if (lhFar >= 0.999) return lhSeaOpen(ro, dIn);
  return mix(lhSeaNear(ro, dIn), lhSeaOpen(ro, dIn), lhFar);
}

vec4 lhMist(vec3 lhRo, vec3 lhD) {
  float lhHc = max(dot(lhRo, uUp) - uSeaD, 0.5);
  float lhDy = dot(lhD, uUp);
  float lhT;
  float lhTau;
  if (lhDy < 0.0) {
    lhT = lhHc / max(-lhDy, 0.0015);
    lhTau = 0.0050 * (1.0 - exp(-lhHc / 3.0)) / max(-lhDy, 0.0015) * smoothstep(300.0, 1500.0, lhT);
  } else {
    lhT = 30000.0;
    lhTau = 0.0050 * (1.0 - exp(-lhHc / 3.0)) / 0.0015 * exp(-lhDy / 0.006);
  }
  float lhAz = atan(dot(lhD, uRight), dot(lhD, uFwd));
  lhTau *= 0.65 + 0.7 * lhNoise(vec2(lhAz * 9.0 + uTime * 0.012, log(lhT) * 1.5 + uTime * 0.004));
  float lhAmt = 1.0 - exp(-lhTau);
  vec3 lhDh = lhD - uUp * lhDy;
  vec3 lhHDir = dot(lhDh, lhDh) > 1e-8 ? normalize(lhDh) : uFwd;
  vec3 lhCol = mix(lhSky(normalize(lhHDir + uUp * 0.012)), vec3(0.70, 0.66, 0.67), 0.12 + 0.18 * clamp(-lhDy / 0.02, 0.0, 1.0));
  return vec4(lhCol, lhAmt);
}
