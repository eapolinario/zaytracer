const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");

// ============================================================================
// Io Backend
// ============================================================================

/// The `std.Io` implementation is chosen at build time via `-Dio=`.
///
/// * `threaded`        - thread pool backed, supports concurrency (default)
/// * `single_threaded` - no concurrency support; `Io.async`/`Io.concurrent`
///                       are unavailable, but blocking file I/O and the
///                       futex-based `Io.Mutex` still work
/// * `evented`         - io_uring on Linux, kqueue on BSD, Dispatch on Darwin
const IoBackend = switch (build_options.io_impl) {
    .threaded, .single_threaded => struct {
        state: std.Io.Threaded,

        fn init(self: *@This(), gpa: std.mem.Allocator) !void {
            self.state = switch (build_options.io_impl) {
                .threaded => .init(gpa, .{}),
                else => .init_single_threaded,
            };
        }

        fn io(self: *@This()) std.Io {
            return self.state.io();
        }

        fn deinit(self: *@This()) void {
            self.state.deinit();
        }
    },
    .evented => struct {
        state: std.Io.Evented,

        fn init(self: *@This(), gpa: std.mem.Allocator) !void {
            comptime checkEventedSupported();
            try self.state.init(gpa, .{});
        }

        fn io(self: *@This()) std.Io {
            return self.state.io();
        }

        fn deinit(self: *@This()) void {
            self.state.deinit();
        }
    },
};

/// `std.Io.Evented` is not usable everywhere. Fail with an actionable message
/// instead of letting the standard library produce confusing errors.
fn checkEventedSupported() void {
    if (std.Io.Evented == void) @compileError(
        "-Dio=evented is not supported on this target; use -Dio=threaded",
    );
    // Zig 0.16.0 ships a std.Io.Uring that cannot compile at all: it lets
    // error.ReadOnlyFileSystem escape dirOpenDir and dirRealPathFile, which are
    // declared to return Dir.OpenError and Dir.RealPathFileError respectively.
    //
    // Upstream bug:  https://codeberg.org/ziglang/zig/issues/32023
    //                (duplicate of https://codeberg.org/ziglang/zig/issues/31828)
    // Fixed by:      https://codeberg.org/ziglang/zig/pulls/31764, merged to
    //                master on 2026-05-27, after 0.16.0 was tagged.
    //
    // Guarded on exactly 0.16.0: it is the only released version verified to be
    // affected, and master already carries the fix. `Uring` is looked up with
    // `@hasDecl` because master renamed the file to `IoUring.zig`.
    if (@hasDecl(std.Io, "Uring")) {
        const broken_release: std.SemanticVersion = .{ .major = 0, .minor = 16, .patch = 0 };
        if (std.Io.Evented == std.Io.Uring and builtin.zig_version.order(broken_release) == .eq) @compileError(
            "-Dio=evented does not compile on Zig 0.16.0: std.Io.Uring lets " ++
                "error.ReadOnlyFileSystem escape Dir.OpenError and Dir.RealPathFileError. " ++
                "This is an upstream standard library bug, not a zaytracer bug: " ++
                "https://codeberg.org/ziglang/zig/issues/32023 (fixed on master by PR 31764). " ++
                "Use -Dio=threaded on this compiler.",
        );
    }
}

// ============================================================================
// Math Utilities
// ============================================================================

fn degreesToRadians(degrees: f64) f64 {
    return degrees * std.math.pi / 180.0;
}

// ============================================================================
// Random Utilities
// ============================================================================

fn randomFloat(rng: std.Random) f64 {
    return rng.float(f64);
}

fn randomFloatRange(rng: std.Random, min: f64, max: f64) f64 {
    return min + (max - min) * randomFloat(rng);
}

fn randomVec3Range(rng: std.Random, min: f64, max: f64) Vec3 {
    return Vec3{
        randomFloatRange(rng, min, max),
        randomFloatRange(rng, min, max),
        randomFloatRange(rng, min, max),
    };
}

fn randomInUnitSphere(rng: std.Random) Vec3 {
    while (true) {
        const p = randomVec3Range(rng, -1.0, 1.0);
        if (lengthSquared(p) < 1.0) {
            return p;
        }
    }
}

fn randomUnitVector(rng: std.Random) Vec3 {
    return unitVector(randomInUnitSphere(rng));
}

fn randomInUnitDisk(rng: std.Random) Vec3 {
    while (true) {
        const p = Vec3{
            randomFloatRange(rng, -1.0, 1.0),
            randomFloatRange(rng, -1.0, 1.0),
            0.0,
        };
        if (lengthSquared(p) < 1.0) {
            return p;
        }
    }
}

// ============================================================================
// Vec3 - 3D Vector/Point/Color (SIMD-optimized)
// ============================================================================

// SIMD vector type - uses hardware vector instructions (AVX/SSE/NEON)
const Vec3 = @Vector(3, f64);

// Type aliases for semantic clarity
const Point3 = Vec3;
const Color = Vec3;

// Helper for construction
pub inline fn vec3(x: f64, y: f64, z: f64) Vec3 {
    return Vec3{ x, y, z };
}

// Arithmetic operations (leverage SIMD operators)
pub inline fn add(a: Vec3, b: Vec3) Vec3 {
    return a + b;
}

pub inline fn sub(a: Vec3, b: Vec3) Vec3 {
    return a - b;
}

pub inline fn mul(v: Vec3, s: f64) Vec3 {
    return v * @as(Vec3, @splat(s));
}

pub inline fn mulVec(a: Vec3, b: Vec3) Vec3 {
    return a * b;
}

pub inline fn div(v: Vec3, s: f64) Vec3 {
    return v / @as(Vec3, @splat(s));
}

pub inline fn neg(v: Vec3) Vec3 {
    return -v;
}

// Reduction operations
pub inline fn dot(a: Vec3, b: Vec3) f64 {
    return @reduce(.Add, a * b);
}

pub inline fn lengthSquared(v: Vec3) f64 {
    return dot(v, v);
}

pub inline fn length(v: Vec3) f64 {
    return @sqrt(lengthSquared(v));
}

pub inline fn unitVector(v: Vec3) Vec3 {
    return div(v, length(v));
}

// Cross product (requires shuffling)
pub inline fn cross(a: Vec3, b: Vec3) Vec3 {
    const a_yzx = @shuffle(f64, a, undefined, [3]i32{ 1, 2, 0 });
    const a_zxy = @shuffle(f64, a, undefined, [3]i32{ 2, 0, 1 });
    const b_yzx = @shuffle(f64, b, undefined, [3]i32{ 1, 2, 0 });
    const b_zxy = @shuffle(f64, b, undefined, [3]i32{ 2, 0, 1 });
    return a_yzx * b_zxy - a_zxy * b_yzx;
}

// Comparison
pub inline fn nearZero(v: Vec3) bool {
    const s = @as(Vec3, @splat(1e-8));
    const abs_v = @abs(v);
    const cmp = abs_v < s;
    return @reduce(.And, cmp);
}

// ============================================================================
// Vector Utilities
// ============================================================================

fn reflect(v: Vec3, n: Vec3) Vec3 {
    return sub(v, mul(n, 2.0 * dot(v, n)));
}

fn refract(uv: Vec3, n: Vec3, etai_over_etat: f64) Vec3 {
    const cos_theta = @min(dot(neg(uv), n), 1.0);
    const r_out_perp = mul(add(uv, mul(n, cos_theta)), etai_over_etat);
    const r_out_parallel = mul(n, -@sqrt(@abs(1.0 - lengthSquared(r_out_perp))));
    return add(r_out_perp, r_out_parallel);
}

/// Unpolarized Fresnel reflectance for a dielectric interface.
///
/// `etai_over_etat` is n_incident / n_transmitted.  The two polarization
/// components and their mean give the fraction of radiance reflected; the
/// complementary fraction is transmitted.  This is the energy-conserving
/// complement to refraction, without a lossy clamp or renormalization.
fn reflectance(cosine: f64, etai_over_etat: f64) f64 {
    const cos_theta = @max(cosine, 0.0);
    const sin_squared = @max(0.0, 1.0 - cos_theta * cos_theta);
    const eta_sin = etai_over_etat * @sqrt(sin_squared);
    if (etai_over_etat != 1.0 and eta_sin >= 1.0) return 1.0;

    const cos_transmitted = @sqrt(@max(0.0, 1.0 - eta_sin * eta_sin));
    const rs_n = etai_over_etat * cos_theta - cos_transmitted;
    const rs_d = etai_over_etat * cos_theta + cos_transmitted;
    const rp_n = etai_over_etat * cos_transmitted - cos_theta;
    const rp_d = etai_over_etat * cos_transmitted + cos_theta;
    const rs = rs_n / rs_d;
    const rp = rp_n / rp_d;
    return 0.5 * (rs * rs + rp * rp);
}

/// Where a ray goes when it meets glass, and whether it went through.
const BentRay = struct {
    direction: Vec3,
    transmitted: bool,
};

/// Both directions produced by a dielectric boundary and their exact Fresnel
/// weights.  Camera paths evaluate both lobes instead of drawing one branch;
/// this removes Fresnel sampling noise while retaining R + T == 1.
const DielectricSplit = struct {
    reflected: BentRay,
    transmitted: BentRay,
    reflectance: f64,
    transmittance: f64,
};

fn splitAtDielectric(unit_direction: Vec3, n: Vec3, etai_over_etat: f64) DielectricSplit {
    const cos_theta = @min(@max(dot(neg(unit_direction), n), 0.0), 1.0);
    const sin_theta = @sqrt(@max(0.0, 1.0 - cos_theta * cos_theta));

    const reflected = BentRay{ .direction = reflect(unit_direction, n), .transmitted = false };
    if (etai_over_etat != 1.0 and etai_over_etat * sin_theta >= 1.0) {
        return .{
            .reflected = reflected,
            .transmitted = .{ .direction = reflected.direction, .transmitted = false },
            .reflectance = 1.0,
            .transmittance = 0.0,
        };
    }

    const r = reflectance(cos_theta, etai_over_etat);
    const transmitted = BentRay{
        .direction = refract(unit_direction, n, etai_over_etat),
        .transmitted = true,
    };
    return .{
        .reflected = reflected,
        .transmitted = transmitted,
        .reflectance = r,
        .transmittance = 1.0 - r,
    };
}

/// Choose between refraction and reflection at a dielectric boundary.
///
/// `n` faces the incoming ray and `etai_over_etat` is the ratio of indices in
/// the direction the ray is travelling. Total internal reflection leaves no
/// choice; otherwise the exact unpolarized Fresnel fraction decides, and the
/// caller's random draw importance-samples one lobe. Camera rendering can avoid
/// this extra variance by calling `splitAtDielectric` and tracing both lobes.
///
/// The supplied normal is selected before this call, so the Fresnel decision
/// is made once and is never repeated with a different surface normal.
fn bendRay(unit_direction: Vec3, n: Vec3, etai_over_etat: f64, rng: std.Random) BentRay {
    const cos_theta = @min(dot(neg(unit_direction), n), 1.0);
    const sin_theta = @sqrt(@max(1.0 - cos_theta * cos_theta, 0.0));

    const cannot_refract = etai_over_etat != 1.0 and etai_over_etat * sin_theta > 1.0;
    if (cannot_refract or reflectance(cos_theta, etai_over_etat) > randomFloat(rng)) {
        return .{ .direction = reflect(unit_direction, n), .transmitted = false };
    }
    return .{ .direction = refract(unit_direction, n, etai_over_etat), .transmitted = true };
}

/// Map a material IOR into the ratio for a ray crossing a geometric surface.
/// An entering ray goes from air to the material; an exiting ray goes the
/// opposite way, so the ratios are reciprocal and use only the geometric side.
fn dielectricIorRatio(refraction_index: f64, geometric_front_face: bool) f64 {
    return if (geometric_front_face) (1.0 / refraction_index) else refraction_index;
}

// ============================================================================
// Material
// ============================================================================

const MaterialType = enum {
    lambertian,
    metal,
    dielectric,
    diffuse_light,
};

/// Whether a material bends light along a single (possibly fuzzed) direction.
/// A photon has to bounce off one of these before it can form a caustic.
fn isSpecular(material_type: MaterialType) bool {
    return switch (material_type) {
        .lambertian, .diffuse_light => false,
        .metal, .dielectric => true,
    };
}

const Material = struct {
    material_type: MaterialType,
    albedo: Color,
    fuzz: f64, // Only used for metal
    refraction_index: f64, // Only used for dielectric
    emission: Color, // Only used for diffuse_light

    pub fn lambertian(albedo: Color) Material {
        return Material{
            .material_type = .lambertian,
            .albedo = albedo,
            .fuzz = 0.0,
            .refraction_index = 0.0,
            .emission = Color{ 0, 0, 0 },
        };
    }

    pub fn metal(albedo: Color, fuzz: f64) Material {
        return Material{
            .material_type = .metal,
            .albedo = albedo,
            .fuzz = if (fuzz < 1.0) fuzz else 1.0,
            .refraction_index = 0.0,
            .emission = Color{ 0, 0, 0 },
        };
    }

    pub fn dielectric(refraction_index: f64) Material {
        return Material{
            .material_type = .dielectric,
            .albedo = Color{ 1.0, 1.0, 1.0 },
            .fuzz = 0.0,
            .refraction_index = refraction_index,
            .emission = Color{ 0, 0, 0 },
        };
    }

    /// A surface that emits light and reflects none of it. This is the only
    /// thing in the renderer that puts light into a closed scene: without one,
    /// a sealed room is lit by nothing but its caustics.
    pub fn diffuseLight(color: Color, intensity: f64) Material {
        return Material{
            .material_type = .diffuse_light,
            .albedo = Color{ 0, 0, 0 },
            .fuzz = 0.0,
            .refraction_index = 0.0,
            .emission = mul(color, intensity),
        };
    }

    /// Light leaving the surface on its own account, before anything bounces.
    ///
    /// One-sided: only the face the geometric normal points out of emits. A
    /// panel hung below a ceiling would otherwise light the gap above it from
    /// a few centimetres away, and direct sampling divides by the square of
    /// that distance.
    pub fn emitted(self: Material, front_face: bool) Color {
        return switch (self.material_type) {
            .diffuse_light => if (front_face) self.emission else Color{ 0, 0, 0 },
            .lambertian, .metal, .dielectric => Color{ 0, 0, 0 },
        };
    }

    pub fn scatter(self: Material, ray_in: Ray, rec: HitRecord, attenuation: *Color, scattered: *Ray, rng: std.Random) bool {
        switch (self.material_type) {
            .lambertian => {
                var scatter_direction = add(rec.normal, randomUnitVector(rng));

                // Catch degenerate scatter direction
                if (nearZero(scatter_direction)) {
                    scatter_direction = rec.normal;
                }

                scattered.* = Ray.init(rec.point, scatter_direction);
                attenuation.* = self.albedo;
                return true;
            },
            .metal => {
                const reflected = reflect(unitVector(ray_in.direction), rec.normal);
                scattered.* = Ray.init(rec.point, add(reflected, mul(randomInUnitSphere(rng), self.fuzz)));
                attenuation.* = self.albedo;
                return dot(scattered.direction, rec.normal) > 0;
            },
            .dielectric => {
                attenuation.* = Color{ 1.0, 1.0, 1.0 };

                // Which side of the glass the ray is on is a question about the
                // solid, not about the shading. On a smooth-shaded mesh the
                // interpolated normal can tilt past the plane of its own
                // triangle, and then it claims a ray leaving the glass is
                // entering it. That inverts the index of refraction, which
                // usually forces a total internal reflection that should never
                // have happened -- a bright or black pixel among its
                // neighbours, which is what the speckle on a smooth-shaded
                // dielectric is made of.
                const ri = dielectricIorRatio(self.refraction_index, rec.geometric_front_face);

                // The triangle's own normal is the physical surface. Choose it
                // before Fresnel so reflection, refraction, and total internal
                // reflection all use one normal and make exactly one random draw.
                // Re-running Fresnel after rejecting a shading-normal result
                // would reweight reflections and bias paths toward transmission.
                const unit_direction = unitVector(ray_in.direction);
                const bent = bendRay(unit_direction, rec.geometric_normal, ri, rng);

                scattered.* = Ray.init(rec.point, bent.direction);
                return true;
            },
            .diffuse_light => {
                // A light source only emits; nothing bounces off it.
                return false;
            },
        }
    }
};

// ============================================================================
// Light Sources
// ============================================================================

const LightType = enum {
    point,
    quad,
};

const Light = struct {
    light_type: LightType,
    /// Where the photon pass emits from. For a quad that is its centre: the
    /// caustic map is built from a point source even when the light has area.
    position: Point3,
    intensity: Color,
    power: f64,

    /// Quad only: a corner of the emitting rectangle and its two edges.
    corner: Point3 = Point3{ 0, 0, 0 },
    edge_u: Vec3 = Vec3{ 0, 0, 0 },
    edge_v: Vec3 = Vec3{ 0, 0, 0 },
    /// Quad only: radiance leaving the surface. Should match the emission of
    /// the diffuse_light material on the quad's own geometry, or the lamp will
    /// not look as bright as the light it casts.
    emission: Color = Color{ 0, 0, 0 },

    pub fn pointLight(position: Point3, intensity: Color, power: f64) Light {
        return Light{
            .light_type = .point,
            .position = position,
            .intensity = intensity,
            .power = power,
        };
    }

    /// A rectangular area light spanning `corner + s*edge_u + t*edge_v` for
    /// s, t in [0, 1], emitting from the face `edge_u x edge_v` points out of.
    /// Pass the same corner and edges to `SceneData.addQuad` and the lamp's
    /// geometry will face the same way as the light it stands for.
    ///
    /// `emission` is the radiance leaving the surface; the flux the caustic
    /// pass emits is derived from it, so the lamp's brightness and the caustics
    /// it throws cannot drift apart.
    pub fn quadLight(corner: Point3, edge_u: Vec3, edge_v: Vec3, emission: Color) Light {
        const brightest = @max(@max(emission[0], emission[1]), emission[2]);
        const hue = if (brightest > 0.0) div(emission, brightest) else Color{ 1, 1, 1 };
        const quad_area = length(cross(edge_u, edge_v));

        return Light{
            .light_type = .quad,
            .position = add(corner, mul(add(edge_u, edge_v), 0.5)),
            .intensity = hue,
            // Radiant flux of a lambertian emitter: radiance x area x pi.
            .power = std.math.pi * quad_area * brightest,
            .corner = corner,
            .edge_u = edge_u,
            .edge_v = edge_v,
            .emission = emission,
        };
    }

    pub fn area(self: Light) f64 {
        return switch (self.light_type) {
            .point => 0.0,
            .quad => length(cross(self.edge_u, self.edge_v)),
        };
    }

    /// Light arriving straight from this source at a lambertian surface, found
    /// by sampling the source rather than waiting for a bounce to stumble into
    /// it. Without this a small lamp in a closed room is almost pure noise.
    ///
    /// Point lights return nothing: they exist only to drive the caustic map,
    /// and always have. Making them cast direct light too would relight every
    /// scene that uses one.
    pub fn sampleDirect(
        self: Light,
        world: BVH,
        point: Point3,
        normal: Vec3,
        albedo: Color,
        rng: std.Random,
    ) Color {
        if (self.light_type != .quad) return Color{ 0, 0, 0 };

        const on_light = add(add(
            self.corner,
            mul(self.edge_u, randomFloat(rng)),
        ), mul(self.edge_v, randomFloat(rng)));

        const to_light = sub(on_light, point);
        const distance_squared = lengthSquared(to_light);
        if (distance_squared <= 0.0) return Color{ 0, 0, 0 };

        const distance = @sqrt(distance_squared);
        const direction = div(to_light, distance);

        const cos_surface = dot(normal, direction);
        if (cos_surface <= 0.0) return Color{ 0, 0, 0 };

        // One-sided, matching the diffuse_light material: the emitting face is
        // the one the quad's normal points out of, which for a ceiling panel is
        // downwards. Without this a point on the ceiling a few centimetres
        // above the panel samples it across almost no distance at all, and the
        // 1/d^2 below turns into a white speck that no amount of sampling
        // averages away.
        const light_normal = unitVector(cross(self.edge_u, self.edge_v));
        const cos_light = -dot(light_normal, direction);
        if (cos_light <= 1e-8) return Color{ 0, 0, 0 };

        // Stop short of the light itself, or the lamp shadows its own surface.
        var occluder: HitRecord = undefined;
        if (world.hit(
            Ray.init(point, direction),
            Interval{ .min = 0.001, .max = distance - 0.001 },
            &occluder,
        )) {
            return Color{ 0, 0, 0 };
        }

        // Lambertian BRDF (albedo/pi) times the geometry term that converts the
        // area sample into a solid angle.
        const geometry = cos_surface * cos_light * self.area() / distance_squared;
        return mulVec(mul(albedo, geometry / std.math.pi), self.emission);
    }
};

// ============================================================================
// Photon
// ============================================================================

const Photon = struct {
    position: Point3,
    direction: Vec3, // Incoming direction
    power: Color, // RGB power/flux
};

// ============================================================================
// Ray
// ============================================================================

const Ray = struct {
    origin: Point3,
    direction: Vec3,

    pub fn init(origin: Point3, direction: Vec3) Ray {
        return Ray{ .origin = origin, .direction = direction };
    }

    pub inline fn at(self: Ray, t: f64) Point3 {
        return add(self.origin, mul(self.direction, t));
    }
};

/// Four ray lanes stored separately by component so vector operations can
/// process every active lane at once. `active_mask` is the source of truth:
/// lanes whose bit is clear have escaped, exhausted, or been terminated and
/// must not participate in further intersection work.
const Vec3Packet4 = struct {
    x: @Vector(4, f64),
    y: @Vector(4, f64),
    z: @Vector(4, f64),

    fn fromRays(rays: [4]Ray, getter: enum { origin, direction }) Vec3Packet4 {
        var packet = Vec3Packet4{
            .x = undefined,
            .y = undefined,
            .z = undefined,
        };
        inline for (0..4) |lane| {
            const value = if (getter == .origin) rays[lane].origin else rays[lane].direction;
            packet.x[lane] = value[0];
            packet.y[lane] = value[1];
            packet.z[lane] = value[2];
        }
        return packet;
    }
};

const RayPacket4 = struct {
    origin: Vec3Packet4,
    direction: Vec3Packet4,
    active_mask: u32,

    fn init(rays: [4]Ray) RayPacket4 {
        return .{
            .origin = Vec3Packet4.fromRays(rays, .origin),
            .direction = Vec3Packet4.fromRays(rays, .direction),
            .active_mask = 0b1111,
        };
    }

    fn getLane(self: RayPacket4, index: usize) Ray {
        const ox: [4]f64 = @as([4]f64, self.origin.x);
        const oy: [4]f64 = @as([4]f64, self.origin.y);
        const oz: [4]f64 = @as([4]f64, self.origin.z);
        const dx: [4]f64 = @as([4]f64, self.direction.x);
        const dy: [4]f64 = @as([4]f64, self.direction.y);
        const dz: [4]f64 = @as([4]f64, self.direction.z);
        return Ray.init(
            Vec3{ ox[index], oy[index], oz[index] },
            Vec3{ dx[index], dy[index], dz[index] },
        );
    }

    fn isLaneActive(self: RayPacket4, index: usize) bool {
        return (self.active_mask & (@as(u32, 1) << @intCast(index))) != 0;
    }
};

const HitPacket4 = struct {
    records: [4]HitRecord,
    hit_mask: u32,
};

// ============================================================================
// Interval
// ============================================================================

const Interval = struct {
    min: f64,
    max: f64,

    pub fn contains(self: Interval, x: f64) bool {
        return self.min <= x and x <= self.max;
    }

    pub fn surrounds(self: Interval, x: f64) bool {
        return self.min < x and x < self.max;
    }

    pub fn expand(self: Interval, delta: f64) Interval {
        const padding = delta / 2.0;
        return Interval{
            .min = self.min - padding,
            .max = self.max + padding,
        };
    }

    pub fn size(self: Interval) f64 {
        return self.max - self.min;
    }

    pub const empty = Interval{ .min = std.math.inf(f64), .max = -std.math.inf(f64) };
};

// ============================================================================
// AABB - Axis-Aligned Bounding Box
// ============================================================================

const AABB = struct {
    x: Interval,
    y: Interval,
    z: Interval,

    pub fn init(x: Interval, y: Interval, z: Interval) AABB {
        return AABB{ .x = x, .y = y, .z = z };
    }

    pub fn fromPoints(a: Point3, b: Point3) AABB {
        // Create AABB from two corner points
        return AABB{
            .x = Interval{ .min = @min(a[0], b[0]), .max = @max(a[0], b[0]) },
            .y = Interval{ .min = @min(a[1], b[1]), .max = @max(a[1], b[1]) },
            .z = Interval{ .min = @min(a[2], b[2]), .max = @max(a[2], b[2]) },
        };
    }

    pub fn fromBoxes(box0: AABB, box1: AABB) AABB {
        // Create AABB that encloses two boxes
        return AABB{
            .x = Interval{
                .min = @min(box0.x.min, box1.x.min),
                .max = @max(box0.x.max, box1.x.max),
            },
            .y = Interval{
                .min = @min(box0.y.min, box1.y.min),
                .max = @max(box0.y.max, box1.y.max),
            },
            .z = Interval{
                .min = @min(box0.z.min, box1.z.min),
                .max = @max(box0.z.max, box1.z.max),
            },
        };
    }

    pub fn axis(self: AABB, n: usize) Interval {
        return switch (n) {
            0 => self.x,
            1 => self.y,
            2 => self.z,
            else => unreachable,
        };
    }

    pub fn hit(self: AABB, ray: Ray, ray_t: Interval) bool {
        const ray_orig = ray.origin;
        const ray_dir = ray.direction;

        var t_min = ray_t.min;
        var t_max = ray_t.max;

        // Check intersection with each axis slab
        inline for (0..3) |axis_idx| {
            const ax = self.axis(axis_idx);
            const inv_d = 1.0 / ray_dir[axis_idx];

            const t0 = (ax.min - ray_orig[axis_idx]) * inv_d;
            const t1 = (ax.max - ray_orig[axis_idx]) * inv_d;

            if (inv_d < 0.0) {
                t_min = @max(t_min, t1);
                t_max = @min(t_max, t0);
            } else {
                t_min = @max(t_min, t0);
                t_max = @min(t_max, t1);
            }

            if (t_max <= t_min) {
                return false;
            }
        }

        return true;
    }

    /// Test one AABB against four rays. Lane masks are kept active separately,
    /// so BVH traversal can leave holes instead of compacting or renumbering the
    /// packet. This is the lane-mask primitive used by BVH packet traversal.
    pub fn hitPacket4(
        self: AABB,
        packet: RayPacket4,
        ray_t: [4]Interval,
        active_mask: u32,
    ) u32 {
        const ones = @as(@Vector(4, f64), @splat(1.0));
        var t_min = @Vector(4, f64){ ray_t[0].min, ray_t[1].min, ray_t[2].min, ray_t[3].min };
        var t_max = @Vector(4, f64){ ray_t[0].max, ray_t[1].max, ray_t[2].max, ray_t[3].max };

        inline for (0..3) |axis_idx| {
            const ax = self.axis(axis_idx);
            const origin = switch (axis_idx) {
                0 => packet.origin.x,
                1 => packet.origin.y,
                2 => packet.origin.z,
                else => unreachable,
            };
            const direction = switch (axis_idx) {
                0 => packet.direction.x,
                1 => packet.direction.y,
                2 => packet.direction.z,
                else => unreachable,
            };

            const zeros = @as(@Vector(4, f64), @splat(0.0));
            const dir_zero = direction == zeros;
            const outside = dir_zero & ((origin < @as(@Vector(4, f64), @splat(ax.min))) | (origin > @as(@Vector(4, f64), @splat(ax.max))));

            t_min = @select(f64, outside, @as(@Vector(4, f64), @splat(std.math.inf(f64))), t_min);
            t_max = @select(f64, outside, @as(@Vector(4, f64), @splat(-std.math.inf(f64))), t_max);

            const safe_direction = @select(f64, dir_zero, ones, direction);
            const inv_d = ones / safe_direction;
            var t0 = (@as(@Vector(4, f64), @splat(ax.min)) - origin) * inv_d;
            var t1 = (@as(@Vector(4, f64), @splat(ax.max)) - origin) * inv_d;

            t0 = @select(f64, dir_zero, t_min, t0);
            t1 = @select(f64, dir_zero, t_max, t1);

            const negative = direction < zeros;

            t_min = @max(t_min, @select(f64, negative, t1, t0));
            t_max = @min(t_max, @select(f64, negative, t0, t1));
        }

        var result: u32 = 0;
        inline for (0..4) |lane| {
            const active = (active_mask & (@as(u32, 1) << @intCast(lane))) != 0;
            if (active and t_max[lane] > t_min[lane]) {
                result |= @as(u32, 1) << @intCast(lane);
            }
        }
        return result;
    }

    pub fn longestAxis(self: AABB) usize {
        const x_size = self.x.size();
        const y_size = self.y.size();
        const z_size = self.z.size();

        if (x_size > y_size) {
            return if (x_size > z_size) 0 else 2;
        } else {
            return if (y_size > z_size) 1 else 2;
        }
    }

    pub const empty = AABB{
        .x = Interval.empty,
        .y = Interval.empty,
        .z = Interval.empty,
    };
};

// ============================================================================
// Hit Record
// ============================================================================

const HitRecord = struct {
    point: Point3,
    /// The normal used for shading. On a smooth-shaded mesh this is
    /// interpolated across the triangle and is not perpendicular to it.
    normal: Vec3,
    /// The normal the surface actually has: perpendicular to the triangle that
    /// was hit. Refraction needs this to tell which side of the glass the ray
    /// is really on, because the interpolated normal can disagree.
    geometric_normal: Vec3,
    material: Material,
    t: f64,
    /// Whether the ray struck the outward side, according to `normal`.
    front_face: bool,
    /// The same question answered by `geometric_normal`. The two disagree near
    /// silhouettes, where interpolation tilts the shading normal past the
    /// plane of the triangle.
    geometric_front_face: bool,

    /// Record both normals, each turned to face the incoming ray.
    ///
    /// `outward_shading` may equal `outward_geometric` -- on a sphere, or on a
    /// flat-shaded triangle, there is only one normal to speak of.
    pub fn setFaceNormal(self: *HitRecord, ray: Ray, outward_shading: Vec3, outward_geometric: Vec3) void {
        self.front_face = dot(ray.direction, outward_shading) < 0;
        self.normal = if (self.front_face) outward_shading else neg(outward_shading);

        self.geometric_front_face = dot(ray.direction, outward_geometric) < 0;
        self.geometric_normal = if (self.geometric_front_face) outward_geometric else neg(outward_geometric);
    }
};

// ============================================================================
// Hittable - Sphere
// ============================================================================

const Sphere = struct {
    center: Point3,
    radius: f64,
    material: Material,

    pub fn init(center: Point3, radius: f64, material: Material) Sphere {
        return Sphere{ .center = center, .radius = radius, .material = material };
    }

    pub fn boundingBox(self: Sphere) AABB {
        const rvec = Vec3{ self.radius, self.radius, self.radius };
        return AABB.fromPoints(sub(self.center, rvec), add(self.center, rvec));
    }

    pub fn hit(self: Sphere, ray: Ray, ray_t: Interval, rec: *HitRecord) bool {
        const oc = sub(self.center, ray.origin);
        const a = lengthSquared(ray.direction);
        const h = dot(ray.direction, oc);
        const c = lengthSquared(oc) - self.radius * self.radius;
        const discriminant = h * h - a * c;

        if (discriminant < 0) {
            return false;
        }

        const sqrtd = @sqrt(discriminant);

        // Find the nearest root that lies in the acceptable range
        var root = (h - sqrtd) / a;
        if (!ray_t.surrounds(root)) {
            root = (h + sqrtd) / a;
            if (!ray_t.surrounds(root)) {
                return false;
            }
        }

        rec.t = root;
        rec.point = ray.at(rec.t);
        rec.material = self.material;
        const outward_normal = div(sub(rec.point, self.center), self.radius);
        rec.setFaceNormal(ray, outward_normal, outward_normal);

        return true;
    }
};

// ============================================================================
// Hittable - Triangle
// ============================================================================

const Triangle = struct {
    // Vertex positions
    v0: Point3,
    v1: Point3,
    v2: Point3,

    // Vertex normals (for smooth shading)
    n0: Vec3,
    n1: Vec3,
    n2: Vec3,
    has_normals: bool,

    // Material
    material: Material,

    // Precomputed edges (performance optimization)
    edge1: Vec3, // v1 - v0
    edge2: Vec3, // v2 - v0

    /// Initialize triangle with flat shading (face normal)
    pub fn init(v0: Point3, v1: Point3, v2: Point3, material: Material) Triangle {
        const edge1 = sub(v1, v0);
        const edge2 = sub(v2, v0);
        const flat_normal = unitVector(cross(edge1, edge2));

        return Triangle{
            .v0 = v0,
            .v1 = v1,
            .v2 = v2,
            .n0 = flat_normal,
            .n1 = flat_normal,
            .n2 = flat_normal,
            .has_normals = false,
            .material = material,
            .edge1 = edge1,
            .edge2 = edge2,
        };
    }

    /// Initialize triangle with smooth shading (interpolated vertex normals)
    pub fn initWithNormals(
        v0: Point3,
        v1: Point3,
        v2: Point3,
        n0: Vec3,
        n1: Vec3,
        n2: Vec3,
        material: Material,
    ) Triangle {
        return Triangle{
            .v0 = v0,
            .v1 = v1,
            .v2 = v2,
            .n0 = unitVector(n0), // Normalize inputs
            .n1 = unitVector(n1),
            .n2 = unitVector(n2),
            .has_normals = true,
            .material = material,
            .edge1 = sub(v1, v0),
            .edge2 = sub(v2, v0),
        };
    }

    /// Compute axis-aligned bounding box for the triangle
    pub fn boundingBox(self: Triangle) AABB {
        // Find min/max of triangle vertices for each axis
        const min_x = @min(@min(self.v0[0], self.v1[0]), self.v2[0]);
        const max_x = @max(@max(self.v0[0], self.v1[0]), self.v2[0]);
        const min_y = @min(@min(self.v0[1], self.v1[1]), self.v2[1]);
        const max_y = @max(@max(self.v0[1], self.v1[1]), self.v2[1]);
        const min_z = @min(@min(self.v0[2], self.v1[2]), self.v2[2]);
        const max_z = @max(@max(self.v0[2], self.v1[2]), self.v2[2]);

        // Add epsilon to prevent degenerate boxes (flat triangles have zero volume otherwise)
        const epsilon = 0.0001;

        return AABB{
            .x = Interval{ .min = min_x - epsilon, .max = max_x + epsilon },
            .y = Interval{ .min = min_y - epsilon, .max = max_y + epsilon },
            .z = Interval{ .min = min_z - epsilon, .max = max_z + epsilon },
        };
    }

    /// Möller-Trumbore ray-triangle intersection algorithm
    /// Returns true if ray hits triangle, fills in hit record with barycentric-interpolated normal
    pub fn hit(self: Triangle, ray: Ray, ray_t: Interval, rec: *HitRecord) bool {
        const epsilon = 1e-8;

        // Step 1: Calculate determinant (tests if ray is parallel to triangle)
        const pvec = cross(ray.direction, self.edge2);
        const det = dot(self.edge1, pvec);

        // If determinant is near zero, ray is parallel to triangle
        if (@abs(det) < epsilon) {
            return false;
        }

        const inv_det = 1.0 / det;

        // Step 2: Calculate u parameter (first barycentric coordinate)
        const tvec = sub(ray.origin, self.v0);
        const u = dot(tvec, pvec) * inv_det;

        // Check if intersection is outside triangle (u bounds)
        if (u < 0.0 or u > 1.0) {
            return false;
        }

        // Step 3: Calculate v parameter (second barycentric coordinate)
        const qvec = cross(tvec, self.edge1);
        const v = dot(ray.direction, qvec) * inv_det;

        // Check if intersection is outside triangle (v bounds)
        if (v < 0.0 or u + v > 1.0) {
            return false;
        }

        // Step 4: Calculate t (distance along ray)
        const t = dot(self.edge2, qvec) * inv_det;

        // Check if intersection is within valid ray interval
        if (!ray_t.surrounds(t)) {
            return false;
        }

        // Step 5: Valid hit! Fill in hit record
        rec.t = t;
        rec.point = ray.at(t);
        rec.material = self.material;

        // Interpolate normal using barycentric coordinates
        // Barycentric coords: (w, u, v) where w = 1-u-v
        // These are weights for (v0, v1, v2)
        const w = 1.0 - u - v;

        // The triangle's own normal. `pvec` is already cross(direction, edge2),
        // so this cannot reuse it; the cross product is recomputed instead of
        // stored, to keep Triangle small enough to stay cache-friendly across
        // a quarter of a million of them.
        const geometric_normal = unitVector(cross(self.edge1, self.edge2));

        const outward_normal = if (self.has_normals)
            // SMOOTH SHADING: Interpolate vertex normals
            unitVector(add(add(mul(self.n0, w), mul(self.n1, u)), mul(self.n2, v)))
        else
            // FLAT SHADING: Use face normal
            self.n0;

        rec.setFaceNormal(ray, outward_normal, geometric_normal);

        return true;
    }
};

// ============================================================================
// Primitive - Union of all hittable primitives
// ============================================================================

const Primitive = union(enum) {
    sphere: Sphere,
    triangle: Triangle,

    pub fn boundingBox(self: Primitive) AABB {
        return switch (self) {
            .sphere => |s| s.boundingBox(),
            .triangle => |t| t.boundingBox(),
        };
    }

    pub fn material(self: Primitive) Material {
        return switch (self) {
            .sphere => |s| s.material,
            .triangle => |t| t.material,
        };
    }

    pub fn hit(self: Primitive, ray: Ray, ray_t: Interval, rec: *HitRecord) bool {
        return switch (self) {
            .sphere => |s| s.hit(ray, ray_t, rec),
            .triangle => |t| t.hit(ray, ray_t, rec),
        };
    }
};

// ============================================================================
// BVH - Bounding Volume Hierarchy
// ============================================================================

const BVHNode = struct {
    bbox: AABB,
    left: u32, // Index of left child (or first primitive index if leaf)
    right: u32, // Index of right child (or past-the-end primitive index if leaf)
    is_leaf: bool,

    pub fn makeLeaf(bbox: AABB, first: u32, count: u32) BVHNode {
        return BVHNode{
            .bbox = bbox,
            .left = first,
            .right = first + count,
            .is_leaf = true,
        };
    }

    pub fn makeInterior(bbox: AABB, left: u32, right: u32) BVHNode {
        return BVHNode{
            .bbox = bbox,
            .left = left,
            .right = right,
            .is_leaf = false,
        };
    }
};

const BVH = struct {
    nodes: []BVHNode,
    primitives: []const Primitive,
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, primitives: []Primitive) !BVH {
        if (primitives.len == 0) {
            return BVH{
                .nodes = &[_]BVHNode{},
                .primitives = primitives,
                .allocator = allocator,
            };
        }

        // Allocate maximum possible nodes (2 * n - 1 for binary tree)
        var nodes = try allocator.alloc(BVHNode, 2 * primitives.len);
        var node_count: usize = 0;

        // Build the BVH tree
        _ = try buildBVH(allocator, primitives, 0, nodes, &node_count);

        // Trim to actual size
        nodes = try allocator.realloc(nodes, node_count);

        return BVH{
            .nodes = nodes,
            .primitives = primitives,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: BVH) void {
        self.allocator.free(self.nodes);
    }

    pub fn hit(self: BVH, ray: Ray, ray_t: Interval, rec: *HitRecord) bool {
        if (self.nodes.len == 0) return false;
        return hitNode(self, 0, ray, ray_t, rec);
    }

    /// Intersect four rays together. Lanes retain their own nearest distance
    /// and HitRecord, while the shared BVH nodes are tested with vectorized
    /// AABB slabs. The returned mask marks the lanes that actually hit.
    pub fn hitPacket4(self: BVH, packet: RayPacket4, ray_t: Interval) HitPacket4 {
        var records: [4]HitRecord = undefined;
        var ray_intervals: [4]Interval = undefined;
        for (0..4) |lane| {
            ray_intervals[lane] = ray_t;
        }

        if (self.nodes.len == 0) {
            return .{ .records = records, .hit_mask = 0 };
        }
        return hitNodePacket4(self, 0, packet, ray_intervals, packet.active_mask, &records);
    }

    fn hitNode(self: BVH, node_idx: u32, ray: Ray, ray_t: Interval, rec: *HitRecord) bool {
        const node = self.nodes[node_idx];

        // Early exit if ray doesn't hit bounding box
        if (!node.bbox.hit(ray, ray_t)) {
            return false;
        }

        if (node.is_leaf) {
            // Test all primitives in this leaf
            var hit_anything = false;
            var closest_so_far = ray_t.max;
            var temp_rec: HitRecord = undefined;

            var i = node.left;
            while (i < node.right) : (i += 1) {
                if (self.primitives[i].hit(ray, Interval{ .min = ray_t.min, .max = closest_so_far }, &temp_rec)) {
                    hit_anything = true;
                    closest_so_far = temp_rec.t;
                    rec.* = temp_rec;
                }
            }

            return hit_anything;
        } else {
            // Test both children
            var temp_rec: HitRecord = undefined;
            const hit_left = hitNode(self, node.left, ray, ray_t, &temp_rec);
            const closest_so_far = if (hit_left) temp_rec.t else ray_t.max;

            const hit_right = hitNode(self, node.right, ray, Interval{ .min = ray_t.min, .max = closest_so_far }, rec);

            if (hit_right) {
                return true;
            } else if (hit_left) {
                rec.* = temp_rec;
                return true;
            }

            return false;
        }
    }

    fn hitNodePacket4(
        self: BVH,
        node_idx: u32,
        packet: RayPacket4,
        ray_t: [4]Interval,
        active_mask: u32,
        records: *[4]HitRecord,
    ) HitPacket4 {
        const node = self.nodes[node_idx];
        const node_mask = node.bbox.hitPacket4(packet, ray_t, active_mask);
        if (node_mask == 0) {
            return .{ .records = records.*, .hit_mask = 0 };
        }

        if (node.is_leaf) {
            var hit_mask: u32 = 0;
            for (0..4) |lane| {
                if ((node_mask & (@as(u32, 1) << @intCast(lane))) == 0) continue;

                const ray = packet.getLane(lane);
                var closest_so_far = ray_t[lane].max;
                var temp_rec: HitRecord = undefined;
                var lane_hit = false;

                var i = node.left;
                while (i < node.right) : (i += 1) {
                    if (self.primitives[i].hit(ray, Interval{ .min = ray_t[lane].min, .max = closest_so_far }, &temp_rec)) {
                        lane_hit = true;
                        closest_so_far = temp_rec.t;
                        records[lane] = temp_rec;
                    }
                }

                if (lane_hit) {
                    hit_mask |= @as(u32, 1) << @intCast(lane);
                }
            }
            return .{ .records = records.*, .hit_mask = hit_mask };
        }

        const left = hitNodePacket4(self, node.left, packet, ray_t, node_mask, records);

        var right_ray_t = ray_t;
        for (0..4) |lane| {
            if ((left.hit_mask & (@as(u32, 1) << @intCast(lane))) != 0) {
                right_ray_t[lane].max = left.records[lane].t;
            }
        }

        const right = hitNodePacket4(self, node.right, packet, right_ray_t, node_mask, records);

        var final_records = records.*;
        var hit_mask: u32 = left.hit_mask;
        for (0..4) |lane| {
            if ((right.hit_mask & (@as(u32, 1) << @intCast(lane))) != 0) {
                final_records[lane] = right.records[lane];
                hit_mask |= @as(u32, 1) << @intCast(lane);
            } else if ((left.hit_mask & (@as(u32, 1) << @intCast(lane))) != 0) {
                final_records[lane] = left.records[lane];
            }
        }

        records.* = final_records;
        return .{ .records = final_records, .hit_mask = hit_mask };
    }
};

/// Where a primitive sits along one axis, which is what a split orders by.
inline fn primitiveCentroid(primitive: Primitive, axis: usize) f64 {
    // Coerced to an array because a @Vector cannot be indexed by a value only
    // known at run time, and the axis is chosen per node.
    const center: [3]f64 = switch (primitive) {
        .sphere => |s| s.center,
        .triangle => |t| div(add(add(t.v0, t.v1), t.v2), 3.0),
    };
    return center[axis];
}

/// Move the element that belongs at `n` to `n`, with everything ordering
/// before it ahead of it and everything after behind. Neither side is sorted.
///
/// Quickselect, because the build only ever needs the median. Sorting the whole
/// slice at every node made the build O(n log^2 n) and spent most of that
/// re-sorting data an ancestor had already put in order.
fn selectNth(primitives: []Primitive, n: usize, axis: usize) void {
    if (primitives.len <= 1) return;

    var lo: usize = 0;
    var hi: usize = primitives.len - 1;

    while (lo < hi) {
        // Median of three. Data arriving here is often already ordered on this
        // axis, since an ancestor split on it, and that is exactly the input
        // that makes a first-element pivot quadratic.
        const mid = lo + (hi - lo) / 2;
        const a = primitiveCentroid(primitives[lo], axis);
        const b = primitiveCentroid(primitives[mid], axis);
        const c = primitiveCentroid(primitives[hi], axis);
        const pivot = @max(@min(a, b), @min(@max(a, b), c));

        var i = lo;
        var j = hi;
        while (i <= j) {
            while (primitiveCentroid(primitives[i], axis) < pivot) i += 1;
            while (primitiveCentroid(primitives[j], axis) > pivot) j -= 1;
            if (i > j) break;

            std.mem.swap(Primitive, &primitives[i], &primitives[j]);
            i += 1;
            if (j == 0) break;
            j -= 1;
        }

        // Keep only the side that still contains n, and stop once it is placed.
        if (n <= j and j > lo) {
            hi = j;
        } else if (n >= i and i < hi) {
            lo = i;
        } else {
            break;
        }
    }
}

fn buildBVH(allocator: std.mem.Allocator, primitives: []Primitive, primitive_offset: u32, nodes: []BVHNode, node_count: *usize) !u32 {
    const node_idx = @as(u32, @intCast(node_count.*));
    node_count.* += 1;

    // Compute bounding box for all primitives
    var bbox = primitives[0].boundingBox();
    for (primitives[1..]) |primitive| {
        bbox = AABB.fromBoxes(bbox, primitive.boundingBox());
    }

    // Leaf node if few primitives
    const leaf_threshold = 4;
    if (primitives.len <= leaf_threshold) {
        nodes[node_idx] = BVHNode.makeLeaf(bbox, primitive_offset, @intCast(primitives.len));
        return node_idx;
    }

    // Choose split axis (longest bbox axis)
    const axis = bbox.longestAxis();

    // Put the median in place, with everything ordering before it ahead of it.
    // The split only cares which primitives fall on each side, not what order
    // they sit in once there.
    const mid = primitives.len / 2;
    selectNth(primitives, mid, axis);

    // Recursively build left and right subtrees
    const left_idx = try buildBVH(allocator, primitives[0..mid], primitive_offset, nodes, node_count);
    const right_idx = try buildBVH(allocator, primitives[mid..], primitive_offset + @as(u32, @intCast(mid)), nodes, node_count);

    // Create interior node
    nodes[node_idx] = BVHNode.makeInterior(bbox, left_idx, right_idx);

    return node_idx;
}

// ============================================================================
// Photon Map - Spatial Grid for Caustics
// ============================================================================

// Caustic photon map tuning. The map only holds LS+D photons (see tracePhoton),
// so the budget is spent on directions that can actually reach a specular
// object and the gather radius can be small enough to keep caustics sharp.

/// Photons emitted from the light before rendering.
const photons_emitted: u32 = 1_000_000;
/// Upper bound on how many LS+D photons the map can store. Only a fraction of
/// the emitted photons complete such a path, so this is well below the number
/// emitted.
const photon_map_capacity: usize = 200_000;

/// How much of the photon budget a scene wants. The defaults suit an open,
/// sky-lit scene where most emitted photons escape; a closed room converts a
/// far larger share of them into stored caustic photons and needs a different
/// balance, so this is a scene's to choose.
const PhotonBudget = struct {
    emitted: u32 = photons_emitted,
    capacity: usize = photon_map_capacity,
};
/// Cells per axis in the photon lookup grid. Sized so a cell is roughly the
/// gather radius: too coarse and every gather walks thousands of photons.
const photon_grid_size: u32 = 128;
/// Bounces a photon may take before it is dropped. Only specular bounces
/// continue a path, so this is a budget for reflections and refractions.
const photon_max_bounces: i32 = 8;
/// Radius of the disk searched when estimating caustic radiance. The estimate
/// uses a fixed radius rather than a k-nearest-neighbour query, so this trades
/// sharpness in the bright cores against noise in the sparse areas.
const caustic_gather_radius: f64 = 0.2;
/// Smallest world box, per axis, that the photon grid will cover. The grid is
/// always `photon_grid_size` cells across whatever box it is given, so this
/// doubles as the coarsest cell size the derivation will settle for: 32 units
/// over 128 cells is 0.25, close to the gather radius.
const min_photon_extent: f64 = 32.0;

/// The slice of the world the photon grid covers. A photon that lands outside
/// it is dropped, so getting this wrong costs caustics silently.
const PhotonBounds = struct {
    min: Point3,
    max: Point3,

    pub fn cellSize(self: PhotonBounds, grid_size: u32) Vec3 {
        return div(sub(self.max, self.min), @floatFromInt(grid_size));
    }
};

/// Work out which part of the world is worth covering with photon cells.
///
/// The scene's own bounding box is the wrong answer: the cover scene's ground
/// is a sphere of radius 1000, so the box spans 2000 units, its centre sits 1000
/// units underground, and every cell would be ~15 units across — hundreds of
/// times the gather radius. Caustics only appear near the geometry that focuses
/// them, so the box is anchored on the specular primitives, grown to at least
/// `min_photon_extent` to cover the splash around them, and then clipped to the
/// scene. It is never narrower than the specular geometry it has to hold.
fn derivePhotonBounds(primitives: []const Primitive, scene_box: AABB) PhotonBounds {
    if (primitives.len == 0) {
        const half = min_photon_extent / 2.0;
        return PhotonBounds{
            .min = Point3{ -half, -half, -half },
            .max = Point3{ half, half, half },
        };
    }

    // Photons are only stored after a specular bounce, so those are the objects
    // the grid has to be built around.
    var anchor_box = AABB.empty;
    var specular_count: usize = 0;
    for (primitives) |prim| {
        if (!isSpecular(prim.material().material_type)) continue;
        anchor_box = AABB.fromBoxes(anchor_box, prim.boundingBox());
        specular_count += 1;
    }
    if (specular_count == 0) anchor_box = scene_box;

    var min: Point3 = undefined;
    var max: Point3 = undefined;

    inline for (0..3) |axis| {
        const anchor = anchor_box.axis(axis);
        const scene = scene_box.axis(axis);
        const center = (anchor.min + anchor.max) / 2.0;
        const room = scene.size();
        const bounded = room > 0.0 and std.math.isFinite(room);

        // Never narrower than the specular geometry, and wide enough to catch
        // the splash around it.
        const size = @max(anchor.size(), min_photon_extent);

        if (bounded and room <= size) {
            // The whole scene fits in the grid, so cover all of it: a closed
            // room throws caustics onto its walls, not just onto the floor
            // under the glass.
            min[axis] = scene.min;
            max[axis] = scene.max;
        } else {
            var lo = center - size / 2.0;
            var hi = center + size / 2.0;

            // Clip to the scene rather than sliding the window back inside it.
            // The window is centred on the specular geometry and never
            // narrower, so clipping cannot cut any of it off, and it keeps the
            // box from stretching tens of units into the empty space under a
            // ground sphere just to preserve a nominal extent.
            if (bounded) {
                lo = @max(lo, scene.min);
                hi = @min(hi, scene.max);
            }

            min[axis] = lo;
            max[axis] = hi;
        }
    }

    return PhotonBounds{ .min = min, .max = max };
}

const PhotonMap = struct {
    photons: []Photon,
    allocator: std.mem.Allocator,
    bounds_min: Point3,
    bounds_max: Point3,
    grid_size: u32,
    grid_cells: []std.ArrayList(usize), // Each cell contains photon indices

    pub fn init(allocator: std.mem.Allocator, capacity: usize, bounds_min: Point3, bounds_max: Point3, grid_size: u32) !PhotonMap {
        const photons = try allocator.alloc(Photon, capacity);
        const num_cells = grid_size * grid_size * grid_size;
        var grid_cells = try allocator.alloc(std.ArrayList(usize), num_cells);

        for (0..num_cells) |i| {
            grid_cells[i] = .empty;
        }

        return PhotonMap{
            .photons = photons,
            .allocator = allocator,
            .bounds_min = bounds_min,
            .bounds_max = bounds_max,
            .grid_size = grid_size,
            .grid_cells = grid_cells,
        };
    }

    pub fn deinit(self: *PhotonMap) void {
        for (self.grid_cells) |*cell| {
            cell.deinit(self.allocator);
        }
        self.allocator.free(self.grid_cells);
        self.allocator.free(self.photons);
    }

    pub fn buildGrid(self: *PhotonMap, photon_count: usize) !void {
        // Clear existing grid
        for (self.grid_cells) |*cell| {
            cell.clearRetainingCapacity();
        }

        // Insert photons into grid cells
        var dropped: usize = 0;
        for (0..photon_count) |i| {
            const photon = self.photons[i];
            const cell_idx = self.getCellIndex(photon.position);
            if (cell_idx) |idx| {
                try self.grid_cells[idx].append(self.allocator, i);
            } else {
                // A photon outside the grid contributes to nothing. Losing a
                // few is harmless, but losing a scene's worth is the difference
                // between "no caustics here" and "the bounds are wrong", and
                // that should not be silent.
                dropped += 1;
            }
        }

        if (dropped > 0) {
            std.debug.print(
                "Warning: {d} of {d} photons landed outside the photon grid and were dropped\n",
                .{ dropped, photon_count },
            );
        }
    }

    fn getCellIndex(self: PhotonMap, pos: Point3) ?usize {
        const extent = sub(self.bounds_max, self.bounds_min);
        const rel_pos = sub(pos, self.bounds_min);

        const grid_f = @as(f64, @floatFromInt(self.grid_size));
        const ix = @as(i32, @intFromFloat((rel_pos[0] / extent[0]) * grid_f));
        const iy = @as(i32, @intFromFloat((rel_pos[1] / extent[1]) * grid_f));
        const iz = @as(i32, @intFromFloat((rel_pos[2] / extent[2]) * grid_f));

        if (ix < 0 or ix >= self.grid_size or
            iy < 0 or iy >= self.grid_size or
            iz < 0 or iz >= self.grid_size)
        {
            return null;
        }

        const ux = @as(usize, @intCast(ix));
        const uy = @as(usize, @intCast(iy));
        const uz = @as(usize, @intCast(iz));

        return ux + uy * self.grid_size + uz * self.grid_size * self.grid_size;
    }

    /// Grid coordinates of `pos`, clamped to the grid. Used to walk the cells a
    /// gather sphere actually overlaps.
    fn cellCoordsClamped(self: PhotonMap, pos: Point3) [3]u32 {
        const extent = sub(self.bounds_max, self.bounds_min);
        const rel_pos = sub(pos, self.bounds_min);
        const grid_f = @as(f64, @floatFromInt(self.grid_size));

        var coords: [3]u32 = undefined;
        inline for (0..3) |axis| {
            const scaled = (rel_pos[axis] / extent[axis]) * grid_f;
            coords[axis] = @intFromFloat(std.math.clamp(scaled, 0.0, grid_f - 1.0));
        }
        return coords;
    }

    pub fn estimateRadiance(self: PhotonMap, pos: Point3, normal: Vec3, albedo: Color, max_distance: f64) Color {
        // Nothing was stored outside the mapped volume, so nothing to gather.
        if (self.getCellIndex(pos) == null) return Color{ 0, 0, 0 };

        var flux = Color{ 0, 0, 0 };
        const max_dist_sq = max_distance * max_distance;
        var photon_count: usize = 0;

        // Walk every cell the gather sphere touches. The number of cells follows
        // from the radius instead of being fixed at 3x3x3, so the gather stays
        // correct when the radius is larger than a cell and cheap when it is
        // smaller.
        const radius_vec = Vec3{ max_distance, max_distance, max_distance };
        const lo = self.cellCoordsClamped(sub(pos, radius_vec));
        const hi = self.cellCoordsClamped(add(pos, radius_vec));

        var iz = lo[2];
        while (iz <= hi[2]) : (iz += 1) {
            var iy = lo[1];
            while (iy <= hi[1]) : (iy += 1) {
                var ix = lo[0];
                while (ix <= hi[0]) : (ix += 1) {
                    const cell_idx = @as(usize, ix) +
                        @as(usize, iy) * self.grid_size +
                        @as(usize, iz) * self.grid_size * self.grid_size;

                    for (self.grid_cells[cell_idx].items) |photon_idx| {
                        const photon = self.photons[photon_idx];
                        const diff = sub(photon.position, pos);
                        const dist_sq = lengthSquared(diff);

                        if (dist_sq < max_dist_sq) {
                            // Check if photon is on the correct side (similar hemisphere)
                            const cos_theta = dot(normal, neg(photon.direction));
                            if (cos_theta > 0) {
                                flux = add(flux, photon.power);
                                photon_count += 1;
                            }
                        }
                    }
                }
            }
        }

        if (photon_count > 0) {
            // Density estimate: the flux landing on the gather disk, turned into
            // reflected radiance by the surface BRDF. For a Lambertian surface
            // that BRDF is albedo / pi, which is what tints a caustic with the
            // colour of the surface it lands on.
            const area = std.math.pi * max_dist_sq;
            return div(mulVec(flux, albedo), area * std.math.pi);
        }

        return Color{ 0, 0, 0 };
    }
};

// ============================================================================
// Photon Tracing
// ============================================================================

/// Trace a photon and store it where it lands on a diffuse surface *after* at
/// least one specular bounce, i.e. on an `LS+D` path. Those paths are exactly
/// the ones that form caustics, and they are the ones a plain path tracer is
/// worst at finding.
///
/// A photon that reaches a diffuse surface directly (`LD`) is direct light, not
/// a caustic. Storing it made this a global photon map whose energy was added
/// on top of the path traced result, washing the scene out. The renderer has no
/// direct-lighting term for the point light, so that energy is dropped rather
/// than moved elsewhere: the lamp contributes caustics only, and everything
/// else is lit by the sky.
///
/// The path also ends at the first diffuse hit: continuing it would record
/// `LS+DD` indirect bounces, which is again not caustic energy.
fn tracePhoton(
    ray: Ray,
    world: BVH,
    depth: i32,
    power: Color,
    specular_bounces: u32,
    photons: []Photon,
    photon_count: *usize,
    max_photons: usize,
    rng: std.Random,
) void {
    if (depth <= 0 or photon_count.* >= max_photons) return;

    var rec: HitRecord = undefined;
    if (!world.hit(ray, Interval{ .min = 0.001, .max = std.math.inf(f64) }, &rec)) {
        return;
    }

    switch (rec.material.material_type) {
        .lambertian => {
            // End of the path either way: only a photon that already bounced off
            // a specular surface belongs in a caustic map.
            if (specular_bounces == 0) return;

            photons[photon_count.*] = Photon{
                .position = rec.point,
                .direction = ray.direction,
                .power = power,
            };
            photon_count.* += 1;
        },
        .diffuse_light => {
            // Absorbed. Storing it would paint a caustic onto the lamp itself,
            // and the light's own emission already accounts for this energy.
        },
        .metal, .dielectric => {
            // Use the same scattering implementation as camera paths. In
            // particular, a smooth-shaded dielectric can disagree with its
            // triangle about which side it faces; Material.scatter falls back
            // to the geometric normal in that case. Duplicating the old
            // refraction code here made caustic photons take a different path
            // from camera rays at exactly those silhouette hits.
            var attenuation: Color = undefined;
            var scattered: Ray = undefined;
            if (rec.material.scatter(ray, rec, &attenuation, &scattered, rng)) {
                const new_power = mulVec(power, attenuation);
                tracePhoton(scattered, world, depth - 1, new_power, specular_bounces + 1, photons, photon_count, max_photons, rng);
            }
        },
    }
}

// ============================================================================
// Projection Map - Where a Light Can See Specular Geometry
// ============================================================================

/// Coarse map of the emission directions around a light that reach specular
/// geometry. Photons sent anywhere else can never complete an `LS+D` path, so
/// aiming the budget at the marked directions turns a mostly wasted emission
/// pass into one where nearly every photon has a chance to contribute.
///
/// Cells are uniform in (cos(theta), phi), so all of them subtend the same
/// solid angle: a marked cell can be picked uniformly and the emitted fraction
/// of the sphere is simply the marked fraction of the cells.
const ProjectionMap = struct {
    const theta_cells: usize = 64;
    const phi_cells: usize = 128;
    const cell_count: usize = theta_cells * phi_cells;
    /// Directions probed per cell when deciding whether it sees specular
    /// geometry. Probing is stochastic, so the marked set is dilated afterwards
    /// to recover cells that only clip the edge of an object.
    const probes_per_cell: usize = 16;

    /// Indices of the cells worth emitting into.
    cells: []u32,
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, origin: Point3, world: BVH, rng: std.Random) !ProjectionMap {
        const probed = try allocator.alloc(bool, cell_count);
        defer allocator.free(probed);
        @memset(probed, false);

        var rec: HitRecord = undefined;
        for (0..cell_count) |cell| {
            for (0..probes_per_cell) |_| {
                const ray = Ray.init(origin, sampleCell(cell, rng));
                const hit = world.hit(ray, Interval{ .min = 0.001, .max = std.math.inf(f64) }, &rec);
                if (hit and isSpecular(rec.material.material_type)) {
                    probed[cell] = true;
                    break;
                }
            }
        }

        // A cell is far coarser than most of the geometry, so grow the marked set
        // by one cell in every direction. Emitting into a few extra directions
        // only costs photons; missing a cell loses caustic energy.
        var marked_count: usize = 0;
        const marked = try allocator.alloc(bool, cell_count);
        defer allocator.free(marked);
        for (0..theta_cells) |i| {
            for (0..phi_cells) |j| {
                const cell = i * phi_cells + j;
                marked[cell] = neighbourhoodProbed(probed, i, j);
                if (marked[cell]) marked_count += 1;
            }
        }

        const cells = try allocator.alloc(u32, marked_count);
        var next: usize = 0;
        for (marked, 0..) |is_marked, cell| {
            if (is_marked) {
                cells[next] = @intCast(cell);
                next += 1;
            }
        }

        return ProjectionMap{ .cells = cells, .allocator = allocator };
    }

    pub fn deinit(self: ProjectionMap) void {
        self.allocator.free(self.cells);
    }

    fn neighbourhoodProbed(probed: []const bool, i: usize, j: usize) bool {
        var di: isize = -1;
        while (di <= 1) : (di += 1) {
            const ni = @as(isize, @intCast(i)) + di;
            if (ni < 0 or ni >= theta_cells) continue;

            var dj: isize = -1;
            while (dj <= 1) : (dj += 1) {
                // Azimuth wraps around; polar angle does not.
                const nj = @mod(@as(isize, @intCast(j)) + dj, @as(isize, phi_cells));
                if (probed[@as(usize, @intCast(ni)) * phi_cells + @as(usize, @intCast(nj))]) return true;
            }
        }
        return false;
    }

    /// A direction drawn uniformly from the solid angle of one cell.
    fn sampleCell(cell: usize, rng: std.Random) Vec3 {
        const i = @as(f64, @floatFromInt(cell / phi_cells));
        const j = @as(f64, @floatFromInt(cell % phi_cells));

        const cos_max = 1.0 - 2.0 * i / @as(f64, theta_cells);
        const cos_min = 1.0 - 2.0 * (i + 1.0) / @as(f64, theta_cells);

        const cos_theta = cos_min + (cos_max - cos_min) * randomFloat(rng);
        const phi = 2.0 * std.math.pi * (j + randomFloat(rng)) / @as(f64, phi_cells);
        const sin_theta = @sqrt(@max(0.0, 1.0 - cos_theta * cos_theta));

        return Vec3{ sin_theta * @cos(phi), cos_theta, sin_theta * @sin(phi) };
    }

    /// Fraction of the whole sphere the marked cells cover. Photon power is
    /// scaled by this, so restricting emission redistributes the light's power
    /// instead of adding energy to the scene.
    pub fn sphereFraction(self: ProjectionMap) f64 {
        return @as(f64, @floatFromInt(self.cells.len)) / @as(f64, cell_count);
    }

    pub fn sampleDirection(self: ProjectionMap, rng: std.Random) Vec3 {
        if (self.cells.len == 0) return randomUnitVector(rng);
        return sampleCell(self.cells[rng.uintLessThan(usize, self.cells.len)], rng);
    }
};

fn emitPhotonsFromLight(
    light: Light,
    world: BVH,
    photon_map: *PhotonMap,
    num_photons: u32,
    projection: ProjectionMap,
    rng: std.Random,
) usize {
    var photon_count: usize = 0;
    if (num_photons == 0) return 0;

    // Emission is restricted to the projection map, so a photon stands for the
    // light's power over that solid angle only: aiming the emission
    // redistributes the light's power instead of adding energy to the scene.
    // Without specular geometry there is nothing to aim at, and emission falls
    // back to the whole sphere.
    const emitted_fraction = if (projection.cells.len == 0) 1.0 else projection.sphereFraction();
    const photon_power = mul(light.intensity, light.power * emitted_fraction / @as(f64, @floatFromInt(num_photons)));

    for (0..num_photons) |_| {
        const ray = Ray.init(light.position, projection.sampleDirection(rng));
        tracePhoton(ray, world, photon_max_bounces, photon_power, 0, photon_map.photons, &photon_count, photon_map.photons.len, rng);
    }

    return photon_count;
}

// ============================================================================
// OBJ File Parser
// ============================================================================

const OBJParseError = error{
    InvalidFormat,
    MissingData,
    InvalidIndex,
} || std.mem.Allocator.Error || std.Io.File.OpenError || std.Io.File.Reader.Error;

const OBJData = struct {
    vertices: []Vec3,
    normals: []Vec3,
    faces: []Face,
    mtllibs: []const []const u8,
    allocator: std.mem.Allocator,

    pub fn deinit(self: OBJData) void {
        for (self.faces) |face| {
            if (face.material_name) |name| self.allocator.free(name);
        }
        for (self.mtllibs) |name| self.allocator.free(name);
        self.allocator.free(self.mtllibs);
        self.allocator.free(self.vertices);
        self.allocator.free(self.normals);
        self.allocator.free(self.faces);
    }
};

const Face = struct {
    // Vertex indices (0-based after conversion from OBJ's 1-based)
    v0: u32,
    v1: u32,
    v2: u32,

    // Normal indices (0xFFFFFFFF if not present)
    n0: u32,
    n1: u32,
    n2: u32,

    material_name: ?[]const u8,

    pub fn hasNormals(self: Face) bool {
        return self.n0 != 0xFFFFFFFF and
            self.n1 != 0xFFFFFFFF and
            self.n2 != 0xFFFFFFFF;
    }
};

const VertexDescriptor = struct {
    v: u32, // vertex index (0-based)
    n: u32, // normal index (0-based or 0xFFFFFFFF)
};

fn parseOBJ(allocator: std.mem.Allocator, io: std.Io, filepath: []const u8) !OBJData {
    // Read entire file (reasonable for small-medium meshes up to 50MB)
    const max_file_size = 50 * 1024 * 1024;
    const contents = try std.Io.Dir.cwd().readFileAlloc(io, filepath, allocator, .limited(max_file_size));
    defer allocator.free(contents);

    return parseOBJText(allocator, contents);
}

const MTLData = struct {
    materials: []MTLEntry,
    allocator: std.mem.Allocator,

    pub fn deinit(self: MTLData) void {
        for (self.materials) |material| self.allocator.free(material.name);
        self.allocator.free(self.materials);
    }
};

const MTLEntry = struct {
    name: []const u8,
    kd: Color = Color{ 0.8, 0.8, 0.8 },
    ks: Color = Color{ 0.0, 0.0, 0.0 },
    ns: f64 = 0.0,
    ni: f64 = 1.5,
    opacity: f64 = 1.0,
    illum: u32 = 2,
};

fn parseMTL(allocator: std.mem.Allocator, io: std.Io, filepath: []const u8) !MTLData {
    const max_file_size = 10 * 1024 * 1024;
    const contents = try std.Io.Dir.cwd().readFileAlloc(io, filepath, allocator, .limited(max_file_size));
    defer allocator.free(contents);

    return parseMTLText(allocator, contents);
}

fn finishMTLEntry(materials: *std.ArrayList(MTLEntry), current: *?MTLEntry, allocator: std.mem.Allocator) !void {
    if (current.*) |entry| {
        try materials.append(allocator, entry);
        current.* = null;
    }
}

/// parse the useful subset of Wavefront MTL from in-memory text. Textures and
/// vendor extensions are ignored because this renderer has only analytic
/// material parameters to feed, not UV sampling or image storage.
fn parseMTLText(allocator: std.mem.Allocator, contents: []const u8) !MTLData {
    var materials = try std.ArrayList(MTLEntry).initCapacity(allocator, 8);
    defer materials.deinit(allocator);
    errdefer {
        for (materials.items) |material| allocator.free(material.name);
    }

    var current: ?MTLEntry = null;
    errdefer if (current) |entry| allocator.free(entry.name);

    var line_iter = std.mem.splitScalar(u8, contents, '\n');
    while (line_iter.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (trimmed.len == 0 or trimmed[0] == '#') continue;

        var iter = std.mem.tokenizeAny(u8, trimmed, " \t");
        const keyword = iter.next() orelse continue;

        if (std.mem.eql(u8, keyword, "newmtl")) {
            try finishMTLEntry(&materials, &current, allocator);
            const name = iter.next() orelse return error.InvalidFormat;
            current = MTLEntry{ .name = try allocator.dupe(u8, name) };
        } else if (current) |*entry| {
            if (std.mem.eql(u8, keyword, "Kd")) {
                entry.kd = try parseMTLColor(&iter);
            } else if (std.mem.eql(u8, keyword, "Ks")) {
                entry.ks = try parseMTLColor(&iter);
            } else if (std.mem.eql(u8, keyword, "Ns")) {
                entry.ns = try std.fmt.parseFloat(f64, iter.next() orelse return error.InvalidFormat);
            } else if (std.mem.eql(u8, keyword, "Ni")) {
                entry.ni = try std.fmt.parseFloat(f64, iter.next() orelse return error.InvalidFormat);
            } else if (std.mem.eql(u8, keyword, "d")) {
                entry.opacity = try std.fmt.parseFloat(f64, iter.next() orelse return error.InvalidFormat);
            } else if (std.mem.eql(u8, keyword, "Tr")) {
                const transparency = try std.fmt.parseFloat(f64, iter.next() orelse return error.InvalidFormat);
                entry.opacity = 1.0 - transparency;
            } else if (std.mem.eql(u8, keyword, "illum")) {
                entry.illum = try std.fmt.parseInt(u32, iter.next() orelse return error.InvalidFormat, 10);
            }
        }
    }

    try finishMTLEntry(&materials, &current, allocator);

    return MTLData{
        .materials = try materials.toOwnedSlice(allocator),
        .allocator = allocator,
    };
}

fn parseMTLColor(iter: *std.mem.TokenIterator(u8, .any)) !Color {
    const r = try std.fmt.parseFloat(f64, iter.next() orelse return error.InvalidFormat);
    const g = try std.fmt.parseFloat(f64, iter.next() orelse return error.InvalidFormat);
    const b = try std.fmt.parseFloat(f64, iter.next() orelse return error.InvalidFormat);
    return Color{ r, g, b };
}

/// convert one Wavefront material to zaytracer's much smaller material model.
///
/// the mapping is deliberately lossy: alpha or glass-like illum modes become a
/// dielectric using Ni, because the renderer has no tinted transparency; very
/// shiny materials, or reflection illum modes, become metal, with bright Ks as
/// colour and Ns compressed into fuzz; everything else is Lambertian diffuse Kd,
/// preserving the most common OBJ use case.
fn materialFromMTL(entry: MTLEntry) Material {
    if (entry.opacity < 1.0 or entry.illum == 4 or entry.illum == 6 or entry.illum == 7) {
        return Material.dielectric(if (entry.ni > 0.0) entry.ni else 1.5);
    }

    const ks_brightness = maxComponent(entry.ks);
    if ((entry.ns >= 100.0 and ks_brightness >= 0.5) or entry.illum == 3 or entry.illum == 5) {
        const albedo = if (ks_brightness > 0.0) entry.ks else entry.kd;
        return Material.metal(albedo, metalFuzzFromNs(entry.ns));
    }

    return Material.lambertian(entry.kd);
}

fn maxComponent(v: Vec3) f64 {
    return @max(@max(v[0], v[1]), v[2]);
}

fn metalFuzzFromNs(ns: f64) f64 {
    if (!(ns > 0.0)) return 1.0;
    return @min(1.0, @sqrt(2.0 / (ns + 2.0)));
}

/// The parser proper, split from reading the file so it can be tested against
/// text held in memory. Tests that need a file on disk cannot run in CI, which
/// never fetches a model, and would say more about the fixture than the parser.
fn parseOBJText(allocator: std.mem.Allocator, contents: []const u8) !OBJData {
    // Dynamic arrays for parsed data
    var vertices = try std.ArrayList(Vec3).initCapacity(allocator, 100);
    defer vertices.deinit(allocator);
    var normals = try std.ArrayList(Vec3).initCapacity(allocator, 100);
    defer normals.deinit(allocator);
    var faces = try std.ArrayList(Face).initCapacity(allocator, 100);
    defer faces.deinit(allocator);
    errdefer {
        for (faces.items) |face| {
            if (face.material_name) |name| allocator.free(name);
        }
    }
    var mtllibs = try std.ArrayList([]const u8).initCapacity(allocator, 2);
    defer mtllibs.deinit(allocator);
    errdefer {
        for (mtllibs.items) |name| allocator.free(name);
    }

    var current_material: ?[]const u8 = null;

    // Parse line by line
    var line_iter = std.mem.splitScalar(u8, contents, '\n');
    while (line_iter.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (trimmed.len == 0 or trimmed[0] == '#') continue;

        if (std.mem.startsWith(u8, trimmed, "v ")) {
            try parseVertex(&vertices, trimmed, allocator);
        } else if (std.mem.startsWith(u8, trimmed, "vn ")) {
            try parseNormal(&normals, trimmed, allocator);
        } else if (std.mem.startsWith(u8, trimmed, "f ")) {
            // Counts as they stand at this line, because a negative index
            // counts back from here rather than from the end of the file.
            try parseFace(&faces, trimmed, allocator, vertices.items.len, normals.items.len, current_material);
        } else if (std.mem.startsWith(u8, trimmed, "usemtl ")) {
            current_material = try parseUseMTL(trimmed);
        } else if (std.mem.startsWith(u8, trimmed, "mtllib ")) {
            try parseMTLLibs(&mtllibs, trimmed, allocator);
        }
        // Ignore: vt (textures), s, o, g
    }

    return OBJData{
        .vertices = try vertices.toOwnedSlice(allocator),
        .normals = try normals.toOwnedSlice(allocator),
        .faces = try faces.toOwnedSlice(allocator),
        .mtllibs = try mtllibs.toOwnedSlice(allocator),
        .allocator = allocator,
    };
}

fn parseVertex(vertices: *std.ArrayList(Vec3), line: []const u8, allocator: std.mem.Allocator) !void {
    // Format: "v x y z [w]" - ignore optional w
    var iter = std.mem.tokenizeAny(u8, line, " \t");
    _ = iter.next(); // skip "v"

    const x_str = iter.next() orelse return error.InvalidFormat;
    const y_str = iter.next() orelse return error.InvalidFormat;
    const z_str = iter.next() orelse return error.InvalidFormat;

    const x = try std.fmt.parseFloat(f64, x_str);
    const y = try std.fmt.parseFloat(f64, y_str);
    const z = try std.fmt.parseFloat(f64, z_str);

    try vertices.append(allocator, Vec3{ x, y, z });
}

fn parseNormal(normals: *std.ArrayList(Vec3), line: []const u8, allocator: std.mem.Allocator) !void {
    // Format: "vn x y z"
    var iter = std.mem.tokenizeAny(u8, line, " \t");
    _ = iter.next(); // skip "vn"

    const x_str = iter.next() orelse return error.InvalidFormat;
    const y_str = iter.next() orelse return error.InvalidFormat;
    const z_str = iter.next() orelse return error.InvalidFormat;

    const x = try std.fmt.parseFloat(f64, x_str);
    const y = try std.fmt.parseFloat(f64, y_str);
    const z = try std.fmt.parseFloat(f64, z_str);

    try normals.append(allocator, Vec3{ x, y, z });
}

fn parseUseMTL(line: []const u8) ![]const u8 {
    var iter = std.mem.tokenizeAny(u8, line, " \t");
    _ = iter.next();
    return iter.next() orelse return error.InvalidFormat;
}

fn parseMTLLibs(mtllibs: *std.ArrayList([]const u8), line: []const u8, allocator: std.mem.Allocator) !void {
    var iter = std.mem.tokenizeAny(u8, line, " \t");
    _ = iter.next();

    var found = false;
    while (iter.next()) |name| {
        const owned_name = try allocator.dupe(u8, name);
        mtllibs.append(allocator, owned_name) catch |err| {
            allocator.free(owned_name);
            return err;
        };
        found = true;
    }
    if (!found) return error.InvalidFormat;
}

fn dupeOptionalMaterial(allocator: std.mem.Allocator, material_name: ?[]const u8) !?[]const u8 {
    return if (material_name) |name| try allocator.dupe(u8, name) else null;
}

fn appendFaceWithMaterial(
    faces: *std.ArrayList(Face),
    allocator: std.mem.Allocator,
    face: Face,
    material_name: ?[]const u8,
) !void {
    var face_with_material = face;
    face_with_material.material_name = try dupeOptionalMaterial(allocator, material_name);
    errdefer if (face_with_material.material_name) |name| allocator.free(name);
    try faces.append(allocator, face_with_material);
}

fn parseFace(
    faces: *std.ArrayList(Face),
    line: []const u8,
    allocator: std.mem.Allocator,
    vertices_so_far: usize,
    normals_so_far: usize,
    material_name: ?[]const u8,
) !void {
    // Parse face: "f v1/vt1/vn1 v2/vt2/vn2 v3/vt3/vn3" (or variations)
    var iter = std.mem.tokenizeAny(u8, line, " \t");
    _ = iter.next(); // skip "f"

    const vert1 = iter.next() orelse return error.InvalidFormat;
    const vert2 = iter.next() orelse return error.InvalidFormat;
    const vert3 = iter.next() orelse return error.InvalidFormat;

    const v0_data = try parseVertexDescriptor(vert1, vertices_so_far, normals_so_far);
    const v1_data = try parseVertexDescriptor(vert2, vertices_so_far, normals_so_far);
    const v2_data = try parseVertexDescriptor(vert3, vertices_so_far, normals_so_far);

    try appendFaceWithMaterial(faces, allocator, Face{
        .v0 = v0_data.v,
        .v1 = v1_data.v,
        .v2 = v2_data.v,
        .n0 = v0_data.n,
        .n1 = v1_data.n,
        .n2 = v2_data.n,
        .material_name = null,
    }, material_name);

    // Triangulate if more than 3 vertices (simple fan from v0)
    var prev = v2_data;
    while (iter.next()) |vert| {
        const curr = try parseVertexDescriptor(vert, vertices_so_far, normals_so_far);
        try appendFaceWithMaterial(faces, allocator, Face{
            .v0 = v0_data.v,
            .v1 = prev.v,
            .v2 = curr.v,
            .n0 = v0_data.n,
            .n1 = prev.n,
            .n2 = curr.n,
            .material_name = null,
        }, material_name);
        prev = curr;
    }
}

/// Resolve one OBJ index against how many elements have been defined so far.
///
/// OBJ counts from 1, and also allows counting back from the end: -1 is the
/// most recently defined element. That makes such an index meaningful only at
/// the point in the file where it appears, which is why the count has to come
/// in here rather than being checked later against the totals.
fn resolveOBJIndex(index: i32, defined_so_far: usize) !u32 {
    if (index > 0) {
        // Absolute, so it is validated later against the final counts, once
        // the whole file has been read.
        return @intCast(index - 1);
    }

    if (index == 0) return error.InvalidIndex; // there is no element zero

    const from_end = @as(i64, @intCast(defined_so_far)) + index;
    if (from_end < 0) return error.InvalidIndex; // reaches back before the start

    return @intCast(from_end);
}

fn parseVertexDescriptor(desc: []const u8, vertices_so_far: usize, normals_so_far: usize) !VertexDescriptor {
    // Format: "v/vt/vn" or "v//vn" or "v"
    var iter = std.mem.splitScalar(u8, desc, '/');

    // Vertex index (required; OBJ counts from 1, or back from the end)
    const v_str = iter.next() orelse return error.InvalidFormat;
    const v_index = try resolveOBJIndex(try std.fmt.parseInt(i32, v_str, 10), vertices_so_far);

    // Texture coord (optional, skip)
    _ = iter.next();

    // Normal index (optional)
    var n_index: u32 = 0xFFFFFFFF; // sentinel for "not present"
    if (iter.next()) |n_str| {
        if (n_str.len > 0) {
            n_index = try resolveOBJIndex(try std.fmt.parseInt(i32, n_str, 10), normals_so_far);
        }
    }

    return VertexDescriptor{
        .v = v_index,
        .n = n_index,
    };
}

fn loadOBJMaterials(
    allocator: std.mem.Allocator,
    io: std.Io,
    obj_filepath: []const u8,
    mtllibs: []const []const u8,
    materials: *std.StringHashMap(Material),
    owned_names: *std.ArrayList([]const u8),
) !void {
    for (mtllibs) |mtllib| {
        const material_path = try pathRelativeToObj(allocator, obj_filepath, mtllib);
        defer allocator.free(material_path);

        const mtl_data = try parseMTL(allocator, io, material_path);
        defer mtl_data.deinit();

        for (mtl_data.materials) |entry| {
            if (materials.getPtr(entry.name)) |material| {
                material.* = materialFromMTL(entry);
            } else {
                const name = try allocator.dupe(u8, entry.name);
                errdefer allocator.free(name);
                try materials.put(name, materialFromMTL(entry));
                try owned_names.append(allocator, name);
            }
        }
    }
}

fn pathRelativeToObj(allocator: std.mem.Allocator, obj_filepath: []const u8, sibling: []const u8) ![]u8 {
    if (std.fs.path.isAbsolute(sibling)) return allocator.dupe(u8, sibling);
    if (std.fs.path.dirname(obj_filepath)) |dir| {
        return std.fs.path.join(allocator, &.{ dir, sibling });
    }
    return allocator.dupe(u8, sibling);
}

fn materialForFace(face: Face, default_material: Material, materials: ?*const std.StringHashMap(Material)) Material {
    const map = materials orelse return default_material;
    const name = face.material_name orelse return default_material;
    return map.get(name) orelse default_material;
}

fn buildMeshFromOBJData(
    allocator: std.mem.Allocator,
    obj_data: OBJData,
    default_material: Material,
    materials: ?*const std.StringHashMap(Material),
    format_name: []const u8,
) !Mesh {
    std.debug.print("Loaded {s}: {d} vertices, {d} normals, {d} faces\n", .{
        format_name,
        obj_data.vertices.len,
        obj_data.normals.len,
        obj_data.faces.len,
    });

    var has_normals_count: usize = 0;
    for (obj_data.faces) |face| {
        if (face.v0 >= obj_data.vertices.len or
            face.v1 >= obj_data.vertices.len or
            face.v2 >= obj_data.vertices.len)
        {
            return error.InvalidIndex;
        }

        if (face.hasNormals()) {
            has_normals_count += 1;
            if (face.n0 >= obj_data.normals.len or
                face.n1 >= obj_data.normals.len or
                face.n2 >= obj_data.normals.len)
            {
                return error.InvalidIndex;
            }
        }
    }

    const shading_type = if (has_normals_count == obj_data.faces.len)
        "smooth"
    else if (has_normals_count == 0)
        "flat"
    else
        "mixed";

    std.debug.print("Using {s} shading ({d}/{d} faces with normals)\n", .{
        shading_type,
        has_normals_count,
        obj_data.faces.len,
    });

    var triangles = try allocator.alloc(Triangle, obj_data.faces.len);
    errdefer allocator.free(triangles);

    for (obj_data.faces, 0..) |face, i| {
        const v0 = obj_data.vertices[face.v0];
        const v1 = obj_data.vertices[face.v1];
        const v2 = obj_data.vertices[face.v2];
        const material = materialForFace(face, default_material, materials);

        triangles[i] = if (face.hasNormals())
            Triangle.initWithNormals(
                v0,
                v1,
                v2,
                obj_data.normals[face.n0],
                obj_data.normals[face.n1],
                obj_data.normals[face.n2],
                material,
            )
        else
            Triangle.init(v0, v1, v2, material);
    }

    return Mesh{
        .triangles = triangles,
        .allocator = allocator,
    };
}

const PLYFormat = enum { ascii, binary_little_endian };
const PLYScalarType = enum {
    char,
    uchar,
    short,
    ushort,
    int,
    uint,
    float,
    double,

    fn width(self: PLYScalarType) usize {
        return switch (self) {
            .char, .uchar => 1,
            .short, .ushort => 2,
            .int, .uint, .float => 4,
            .double => 8,
        };
    }

    fn isFloat(self: PLYScalarType) bool {
        return self == .float or self == .double;
    }
};
const PLYProperty = union(enum) {
    scalar: struct { ty: PLYScalarType, name: []const u8 },
    list: struct { count_ty: PLYScalarType, item_ty: PLYScalarType, name: []const u8 },
};
const PLYElement = struct { name: []const u8, count: usize, props: []PLYProperty };
const PLYHeader = struct {
    format: PLYFormat,
    elements: []PLYElement,
    allocator: std.mem.Allocator,

    fn deinit(self: PLYHeader) void {
        for (self.elements) |element| self.allocator.free(element.props);
        self.allocator.free(self.elements);
    }
};
const PLYHeaderResult = struct { header: PLYHeader, body_offset: usize };

fn parsePLY(allocator: std.mem.Allocator, io: std.Io, filepath: []const u8) !OBJData {
    const max_file_size = 50 * 1024 * 1024;
    const contents = try std.Io.Dir.cwd().readFileAlloc(io, filepath, allocator, .limited(max_file_size));
    defer allocator.free(contents);
    return parsePLYText(allocator, contents);
}

/// The parser proper, split from file I/O so ASCII and binary PLY fixtures can
/// live in tests as in-memory bytes rather than checked-in model files.
fn parsePLYText(allocator: std.mem.Allocator, contents: []const u8) !OBJData {
    const parsed = try parsePLYHeader(allocator, contents);
    defer parsed.header.deinit();
    return switch (parsed.header.format) {
        .ascii => parsePLYAsciiBody(allocator, contents[parsed.body_offset..], parsed.header),
        .binary_little_endian => parsePLYBinaryBody(allocator, contents[parsed.body_offset..], parsed.header),
    };
}

fn parsePLYHeader(allocator: std.mem.Allocator, contents: []const u8) !PLYHeaderResult {
    var elements = std.ArrayList(PLYElement).empty;
    errdefer {
        for (elements.items) |element| allocator.free(element.props);
        elements.deinit(allocator);
    }
    var current_name: ?[]const u8 = null;
    var current_count: usize = 0;
    var current_props = std.ArrayList(PLYProperty).empty;
    errdefer current_props.deinit(allocator);
    var format: ?PLYFormat = null;
    var offset: usize = 0;
    var line_no: usize = 0;

    while (offset < contents.len) {
        const start = offset;
        const rel = std.mem.indexOfScalar(u8, contents[offset..], '\n');
        const end = if (rel) |n| offset + n else contents.len;
        offset = if (rel) |_| end + 1 else contents.len;
        var line = contents[start..end];
        if (line.len > 0 and line[line.len - 1] == '\r') line = line[0 .. line.len - 1];
        const trimmed = std.mem.trim(u8, line, " \t");
        line_no += 1;
        if (line_no == 1) {
            if (!std.mem.eql(u8, trimmed, "ply")) return error.InvalidFormat;
            continue;
        }
        if (trimmed.len == 0) continue;
        if (std.mem.eql(u8, trimmed, "end_header")) {
            try finishPLYElement(allocator, &elements, &current_name, &current_count, &current_props);
            return PLYHeaderResult{ .header = .{ .format = format orelse return error.MissingData, .elements = try elements.toOwnedSlice(allocator), .allocator = allocator }, .body_offset = offset };
        }
        if (std.mem.eql(u8, trimmed, "comment") or std.mem.startsWith(u8, trimmed, "comment ")) continue;

        var it = std.mem.tokenizeAny(u8, trimmed, " \t");
        const keyword = it.next() orelse continue;
        if (std.mem.eql(u8, keyword, "format")) {
            const name = it.next() orelse return error.InvalidFormat;
            const version = it.next() orelse return error.InvalidFormat;
            if (!std.mem.eql(u8, version, "1.0") or it.next() != null) return error.InvalidFormat;
            if (std.mem.eql(u8, name, "ascii")) format = .ascii else if (std.mem.eql(u8, name, "binary_little_endian")) format = .binary_little_endian else if (std.mem.eql(u8, name, "binary_big_endian")) return error.UnsupportedFormat else return error.InvalidFormat;
        } else if (std.mem.eql(u8, keyword, "element")) {
            const name = it.next() orelse return error.InvalidFormat;
            const count_text = it.next() orelse return error.InvalidFormat;
            if (it.next() != null) return error.InvalidFormat;
            try finishPLYElement(allocator, &elements, &current_name, &current_count, &current_props);
            current_name = name;
            current_count = try std.fmt.parseInt(usize, count_text, 10);
        } else if (std.mem.eql(u8, keyword, "property")) {
            if (current_name == null) return error.InvalidFormat;
            const first = it.next() orelse return error.InvalidFormat;
            if (std.mem.eql(u8, first, "list")) {
                const count_ty = it.next() orelse return error.InvalidFormat;
                const item_ty = it.next() orelse return error.InvalidFormat;
                const name = it.next() orelse return error.InvalidFormat;
                if (it.next() != null) return error.InvalidFormat;
                try current_props.append(allocator, .{ .list = .{ .count_ty = try parsePLYScalarType(count_ty), .item_ty = try parsePLYScalarType(item_ty), .name = name } });
            } else {
                const name = it.next() orelse return error.InvalidFormat;
                if (it.next() != null) return error.InvalidFormat;
                try current_props.append(allocator, .{ .scalar = .{ .ty = try parsePLYScalarType(first), .name = name } });
            }
        } else return error.InvalidFormat;
    }
    return error.MissingData;
}

fn finishPLYElement(allocator: std.mem.Allocator, elements: *std.ArrayList(PLYElement), current_name: *?[]const u8, current_count: *usize, current_props: *std.ArrayList(PLYProperty)) !void {
    const name = current_name.* orelse return;
    try elements.append(allocator, .{ .name = name, .count = current_count.*, .props = try current_props.toOwnedSlice(allocator) });
    current_name.* = null;
    current_count.* = 0;
    current_props.* = std.ArrayList(PLYProperty).empty;
}

fn parsePLYScalarType(name: []const u8) !PLYScalarType {
    if (std.mem.eql(u8, name, "char") or std.mem.eql(u8, name, "int8")) return .char;
    if (std.mem.eql(u8, name, "uchar") or std.mem.eql(u8, name, "uint8")) return .uchar;
    if (std.mem.eql(u8, name, "short") or std.mem.eql(u8, name, "int16")) return .short;
    if (std.mem.eql(u8, name, "ushort") or std.mem.eql(u8, name, "uint16")) return .ushort;
    if (std.mem.eql(u8, name, "int") or std.mem.eql(u8, name, "int32")) return .int;
    if (std.mem.eql(u8, name, "uint") or std.mem.eql(u8, name, "uint32")) return .uint;
    if (std.mem.eql(u8, name, "float") or std.mem.eql(u8, name, "float32")) return .float;
    if (std.mem.eql(u8, name, "double") or std.mem.eql(u8, name, "float64")) return .double;
    return error.InvalidFormat;
}

fn parsePLYAsciiBody(allocator: std.mem.Allocator, body: []const u8, header: PLYHeader) !OBJData {
    var vertices = std.ArrayList(Vec3).empty;
    defer vertices.deinit(allocator);
    var normals = std.ArrayList(Vec3).empty;
    defer normals.deinit(allocator);
    var faces = std.ArrayList(Face).empty;
    defer faces.deinit(allocator);
    var lines = std.mem.splitScalar(u8, body, '\n');
    for (header.elements) |element| for (0..element.count) |_| {
        const raw = lines.next() orelse return error.MissingData;
        var tokens = std.mem.tokenizeAny(u8, std.mem.trim(u8, raw, " \t\r"), " \t");
        if (std.mem.eql(u8, element.name, "vertex")) try parsePLYAsciiVertex(allocator, &vertices, &normals, element.props, &tokens) else if (std.mem.eql(u8, element.name, "face")) try parsePLYAsciiFace(allocator, &faces, element.props, &tokens, normals.items.len != 0) else try skipPLYAsciiElement(element.props, &tokens);
    };
    return .{ .vertices = try vertices.toOwnedSlice(allocator), .normals = try normals.toOwnedSlice(allocator), .faces = try faces.toOwnedSlice(allocator), .mtllibs = &.{}, .allocator = allocator };
}

fn parsePLYAsciiVertex(allocator: std.mem.Allocator, vertices: *std.ArrayList(Vec3), normals: *std.ArrayList(Vec3), props: []const PLYProperty, tokens: *std.mem.TokenIterator(u8, .any)) !void {
    var x: ?f64 = null;
    var y: ?f64 = null;
    var z: ?f64 = null;
    var nx: ?f64 = null;
    var ny: ?f64 = null;
    var nz: ?f64 = null;
    for (props) |prop| switch (prop) {
        .scalar => |scalar| {
            const v = try std.fmt.parseFloat(f64, tokens.next() orelse return error.MissingData);
            assignPLYVertexField(scalar.name, v, &x, &y, &z, &nx, &ny, &nz);
        },
        .list => |list| try skipPLYAsciiList(list, tokens),
    };
    try vertices.append(allocator, Vec3{ x orelse return error.MissingData, y orelse return error.MissingData, z orelse return error.MissingData });
    if (nx != null and ny != null and nz != null) try normals.append(allocator, Vec3{ nx.?, ny.?, nz.? });
}

fn parsePLYAsciiFace(allocator: std.mem.Allocator, faces: *std.ArrayList(Face), props: []const PLYProperty, tokens: *std.mem.TokenIterator(u8, .any), has_normals: bool) !void {
    var saw = false;
    for (props) |prop| switch (prop) {
        .scalar => {
            _ = tokens.next() orelse return error.MissingData;
        },
        .list => |list| if (std.mem.eql(u8, list.name, "vertex_indices")) {
            if (saw) return error.InvalidFormat;
            saw = true;
            const count = try std.fmt.parseInt(usize, tokens.next() orelse return error.MissingData, 10);
            if (count < 3) return error.InvalidFormat;
            var indices = try std.ArrayList(u32).initCapacity(allocator, count);
            defer indices.deinit(allocator);
            for (0..count) |_| {
                const idx = try std.fmt.parseInt(i64, tokens.next() orelse return error.MissingData, 10);
                if (idx < 0 or idx > std.math.maxInt(u32)) return error.InvalidIndex;
                try indices.append(allocator, @intCast(idx));
            }
            try appendPLYFaceFan(allocator, faces, indices.items, has_normals);
        } else try skipPLYAsciiList(list, tokens),
    };
    if (!saw) return error.MissingData;
}

fn skipPLYAsciiElement(props: []const PLYProperty, tokens: *std.mem.TokenIterator(u8, .any)) !void {
    for (props) |prop| switch (prop) {
        .scalar => {
            _ = tokens.next() orelse return error.MissingData;
        },
        .list => |list| try skipPLYAsciiList(list, tokens),
    };
}
fn skipPLYAsciiList(list: anytype, tokens: *std.mem.TokenIterator(u8, .any)) !void {
    _ = list;
    const count = try std.fmt.parseInt(usize, tokens.next() orelse return error.MissingData, 10);
    for (0..count) |_| _ = tokens.next() orelse return error.MissingData;
}

const PLYBinaryCursor = struct {
    bytes: []const u8,
    offset: usize = 0,
    fn readF64(self: *PLYBinaryCursor, ty: PLYScalarType) !f64 {
        return switch (ty) {
            .char => @floatFromInt(try self.readSigned(1)),
            .uchar => @floatFromInt(try self.readUnsigned(1)),
            .short => @floatFromInt(try self.readSigned(2)),
            .ushort => @floatFromInt(try self.readUnsigned(2)),
            .int => @floatFromInt(try self.readSigned(4)),
            .uint => @floatFromInt(try self.readUnsigned(4)),
            .float => @as(f64, @floatCast(@as(f32, @bitCast(@as(u32, @intCast(try self.readUnsigned(4))))))),
            .double => @bitCast(try self.readUnsigned(8)),
        };
    }
    fn readUsize(self: *PLYBinaryCursor, ty: PLYScalarType) !usize {
        if (ty.isFloat()) return error.InvalidFormat;
        const value = switch (ty) {
            .char, .short, .int => blk: {
                const signed = try self.readSigned(ty.width());
                if (signed < 0) return error.InvalidIndex;
                break :blk @as(u64, @intCast(signed));
            },
            .uchar, .ushort, .uint => try self.readUnsigned(ty.width()),
            .float, .double => unreachable,
        };
        if (value > std.math.maxInt(usize)) return error.InvalidIndex;
        return @intCast(value);
    }
    fn readU32(self: *PLYBinaryCursor, ty: PLYScalarType) !u32 {
        const value = try self.readUsize(ty);
        if (value > std.math.maxInt(u32)) return error.InvalidIndex;
        return @intCast(value);
    }
    fn skipScalar(self: *PLYBinaryCursor, ty: PLYScalarType) !void {
        try self.skipBytes(ty.width());
    }
    fn skipBytes(self: *PLYBinaryCursor, count: usize) !void {
        if (count > self.bytes.len - self.offset) return error.MissingData;
        self.offset += count;
    }
    fn readUnsigned(self: *PLYBinaryCursor, width: usize) !u64 {
        if (width > self.bytes.len - self.offset) return error.MissingData;
        const start = self.offset;
        self.offset += width;
        var result: u64 = 0;
        for (self.bytes[start..self.offset], 0..) |byte, i| result |= @as(u64, byte) << @intCast(i * 8);
        return result;
    }
    fn readSigned(self: *PLYBinaryCursor, width: usize) !i64 {
        const unsigned = try self.readUnsigned(width);
        const shift: u6 = @intCast(64 - width * 8);
        return @as(i64, @bitCast(unsigned << shift)) >> shift;
    }
};

fn parsePLYBinaryBody(allocator: std.mem.Allocator, body: []const u8, header: PLYHeader) !OBJData {
    var vertices = std.ArrayList(Vec3).empty;
    defer vertices.deinit(allocator);
    var normals = std.ArrayList(Vec3).empty;
    defer normals.deinit(allocator);
    var faces = std.ArrayList(Face).empty;
    defer faces.deinit(allocator);
    var cursor = PLYBinaryCursor{ .bytes = body };
    for (header.elements) |element| for (0..element.count) |_| {
        if (std.mem.eql(u8, element.name, "vertex")) try parsePLYBinaryVertex(allocator, &vertices, &normals, element.props, &cursor) else if (std.mem.eql(u8, element.name, "face")) try parsePLYBinaryFace(allocator, &faces, element.props, &cursor, normals.items.len != 0) else try skipPLYBinaryElement(element.props, &cursor);
    };
    return .{ .vertices = try vertices.toOwnedSlice(allocator), .normals = try normals.toOwnedSlice(allocator), .faces = try faces.toOwnedSlice(allocator), .mtllibs = &.{}, .allocator = allocator };
}

fn parsePLYBinaryVertex(allocator: std.mem.Allocator, vertices: *std.ArrayList(Vec3), normals: *std.ArrayList(Vec3), props: []const PLYProperty, cursor: *PLYBinaryCursor) !void {
    var x: ?f64 = null;
    var y: ?f64 = null;
    var z: ?f64 = null;
    var nx: ?f64 = null;
    var ny: ?f64 = null;
    var nz: ?f64 = null;
    for (props) |prop| switch (prop) {
        .scalar => |scalar| assignPLYVertexField(scalar.name, try cursor.readF64(scalar.ty), &x, &y, &z, &nx, &ny, &nz),
        .list => |list| try skipPLYBinaryList(list, cursor),
    };
    try vertices.append(allocator, Vec3{ x orelse return error.MissingData, y orelse return error.MissingData, z orelse return error.MissingData });
    if (nx != null and ny != null and nz != null) try normals.append(allocator, Vec3{ nx.?, ny.?, nz.? });
}

fn parsePLYBinaryFace(allocator: std.mem.Allocator, faces: *std.ArrayList(Face), props: []const PLYProperty, cursor: *PLYBinaryCursor, has_normals: bool) !void {
    var saw = false;
    for (props) |prop| switch (prop) {
        .scalar => |scalar| try cursor.skipScalar(scalar.ty),
        .list => |list| if (std.mem.eql(u8, list.name, "vertex_indices")) {
            if (saw) return error.InvalidFormat;
            saw = true;
            const count = try cursor.readUsize(list.count_ty);
            if (count < 3) return error.InvalidFormat;
            var indices = try std.ArrayList(u32).initCapacity(allocator, count);
            defer indices.deinit(allocator);
            for (0..count) |_| try indices.append(allocator, try cursor.readU32(list.item_ty));
            try appendPLYFaceFan(allocator, faces, indices.items, has_normals);
        } else try skipPLYBinaryList(list, cursor),
    };
    if (!saw) return error.MissingData;
}

fn skipPLYBinaryElement(props: []const PLYProperty, cursor: *PLYBinaryCursor) !void {
    for (props) |prop| switch (prop) {
        .scalar => |scalar| try cursor.skipScalar(scalar.ty),
        .list => |list| try skipPLYBinaryList(list, cursor),
    };
}
fn skipPLYBinaryList(list: anytype, cursor: *PLYBinaryCursor) !void {
    const count = try cursor.readUsize(list.count_ty);
    for (0..count) |_| try cursor.skipScalar(list.item_ty);
}
fn assignPLYVertexField(name: []const u8, value: f64, x: *?f64, y: *?f64, z: *?f64, nx: *?f64, ny: *?f64, nz: *?f64) void {
    if (std.mem.eql(u8, name, "x")) x.* = value;
    if (std.mem.eql(u8, name, "y")) y.* = value;
    if (std.mem.eql(u8, name, "z")) z.* = value;
    if (std.mem.eql(u8, name, "nx")) nx.* = value;
    if (std.mem.eql(u8, name, "ny")) ny.* = value;
    if (std.mem.eql(u8, name, "nz")) nz.* = value;
}
fn appendPLYFaceFan(allocator: std.mem.Allocator, faces: *std.ArrayList(Face), indices: []const u32, has_normals: bool) !void {
    const sentinel: u32 = 0xFFFFFFFF;
    for (1..indices.len - 1) |i| try faces.append(allocator, .{ .v0 = indices[0], .v1 = indices[i], .v2 = indices[i + 1], .n0 = if (has_normals) indices[0] else sentinel, .n1 = if (has_normals) indices[i] else sentinel, .n2 = if (has_normals) indices[i + 1] else sentinel, .material_name = null });
}

// ============================================================================
// Mesh - Collection of Triangles
// ============================================================================

const Mesh = struct {
    triangles: []Triangle,
    allocator: std.mem.Allocator,

    pub fn fromOBJ(
        allocator: std.mem.Allocator,
        io: std.Io,
        filepath: []const u8,
        material: Material,
    ) !Mesh {
        const obj_data = try parseOBJ(allocator, io, filepath);
        defer obj_data.deinit();

        return buildMeshFromOBJData(allocator, obj_data, material, null, "OBJ");
    }

    /// PLY carries the same vertices, normals and faces once parsed, so it
    /// shares everything downstream of the parser with OBJ.
    pub fn fromPLY(
        allocator: std.mem.Allocator,
        io: std.Io,
        filepath: []const u8,
        material: Material,
    ) !Mesh {
        const ply_data = try parsePLY(allocator, io, filepath);
        defer ply_data.deinit();

        return buildMeshFromOBJData(allocator, ply_data, material, null, "PLY");
    }

    pub fn fromOBJWithMaterials(
        allocator: std.mem.Allocator,
        io: std.Io,
        filepath: []const u8,
        default_material: Material,
    ) !Mesh {
        const obj_data = try parseOBJ(allocator, io, filepath);
        defer obj_data.deinit();

        var materials = std.StringHashMap(Material).init(allocator);
        defer materials.deinit();
        var material_names = try std.ArrayList([]const u8).initCapacity(allocator, obj_data.mtllibs.len);
        defer {
            for (material_names.items) |name| allocator.free(name);
            material_names.deinit(allocator);
        }
        try loadOBJMaterials(allocator, io, filepath, obj_data.mtllibs, &materials, &material_names);

        return buildMeshFromOBJData(allocator, obj_data, default_material, &materials, "OBJ");
    }

    pub fn deinit(self: Mesh) void {
        self.allocator.free(self.triangles);
    }

    /// Scale all vertices uniformly by a factor
    pub fn scale(self: *Mesh, factor: f64) void {
        for (self.triangles) |*tri| {
            tri.v0 = mul(tri.v0, factor);
            tri.v1 = mul(tri.v1, factor);
            tri.v2 = mul(tri.v2, factor);
            // Recompute edges
            tri.edge1 = sub(tri.v1, tri.v0);
            tri.edge2 = sub(tri.v2, tri.v0);
        }
    }

    /// Translate all vertices by an offset
    pub fn translate(self: *Mesh, offset: Vec3) void {
        for (self.triangles) |*tri| {
            tri.v0 = add(tri.v0, offset);
            tri.v1 = add(tri.v1, offset);
            tri.v2 = add(tri.v2, offset);
            // Edges remain the same (translation doesn't affect them)
        }
    }

    /// Rotate mesh around Y-axis by angle in degrees
    pub fn rotateY(self: *Mesh, degrees: f64) void {
        const radians = degrees * std.math.pi / 180.0;
        const cos_theta = @cos(radians);
        const sin_theta = @sin(radians);

        for (self.triangles) |*tri| {
            // Rotate vertices
            tri.v0 = rotatePointY(tri.v0, cos_theta, sin_theta);
            tri.v1 = rotatePointY(tri.v1, cos_theta, sin_theta);
            tri.v2 = rotatePointY(tri.v2, cos_theta, sin_theta);

            // Rotate normals if present
            if (tri.has_normals) {
                tri.n0 = rotatePointY(tri.n0, cos_theta, sin_theta);
                tri.n1 = rotatePointY(tri.n1, cos_theta, sin_theta);
                tri.n2 = rotatePointY(tri.n2, cos_theta, sin_theta);
            }

            // Recompute edges
            tri.edge1 = sub(tri.v1, tri.v0);
            tri.edge2 = sub(tri.v2, tri.v0);
        }
    }

    /// The mesh's axis-aligned bounds, taken from the vertices themselves.
    ///
    /// Deliberately not a union of the triangles' bounding boxes: those are
    /// padded by an epsilon so the BVH never sees a zero-thickness slab, and
    /// placing a model with padded bounds would leave it hovering.
    pub fn bounds(self: Mesh) AABB {
        var box = AABB.empty;
        for (self.triangles) |tri| {
            inline for (.{ tri.v0, tri.v1, tri.v2 }) |v| {
                box.x.min = @min(box.x.min, v[0]);
                box.x.max = @max(box.x.max, v[0]);
                box.y.min = @min(box.y.min, v[1]);
                box.y.max = @max(box.y.max, v[1]);
                box.z.min = @min(box.z.min, v[2]);
                box.z.max = @max(box.z.max, v[2]);
            }
        }
        return box;
    }

    /// Centre the mesh on `center` and scale it until its longest side is
    /// `longest_side`.
    ///
    /// Scanned models arrive in whatever units the scanner used and wherever
    /// the scanner's origin happened to be: the XYZ RGB dragon spans about 200
    /// units across and does not straddle the origin. Placing one by hand means
    /// guessing constants that are wrong for the next model.
    pub fn fitTo(self: *Mesh, center: Point3, longest_side: f64) void {
        const box = self.bounds();
        const longest = @max(@max(box.x.size(), box.y.size()), box.z.size());
        if (!(longest > 0.0)) return;

        const box_center = Point3{
            (box.x.min + box.x.max) / 2.0,
            (box.y.min + box.y.max) / 2.0,
            (box.z.min + box.z.max) / 2.0,
        };

        // scale() works about the origin, so the mesh has to visit it first.
        self.translate(neg(box_center));
        self.scale(longest_side / longest);
        self.translate(center);
    }

    /// Drop the mesh straight down until its lowest point rests at `y`.
    pub fn placeOnGround(self: *Mesh, y: f64) void {
        const box = self.bounds();
        self.translate(Vec3{ 0, y - box.y.min, 0 });
    }

    /// Generate smooth vertex normals by averaging face normals
    pub fn generateSmoothNormals(self: *Mesh, allocator: std.mem.Allocator) !void {
        // HashMap to accumulate normals for each unique vertex position
        var vertex_normals = std.AutoHashMap(Vec3Key, Vec3).init(allocator);
        defer vertex_normals.deinit();

        // First pass: accumulate face normals at each vertex
        for (self.triangles) |*tri| {
            // Compute face normal
            const face_normal = unitVector(cross(tri.edge1, tri.edge2));

            // Accumulate at each vertex
            try accumulateNormal(&vertex_normals, tri.v0, face_normal);
            try accumulateNormal(&vertex_normals, tri.v1, face_normal);
            try accumulateNormal(&vertex_normals, tri.v2, face_normal);
        }

        // Second pass: assign averaged normals to triangles
        for (self.triangles) |*tri| {
            tri.n0 = unitVector(vertex_normals.get(Vec3Key.init(tri.v0)) orelse tri.n0);
            tri.n1 = unitVector(vertex_normals.get(Vec3Key.init(tri.v1)) orelse tri.n1);
            tri.n2 = unitVector(vertex_normals.get(Vec3Key.init(tri.v2)) orelse tri.n2);
            tri.has_normals = true;
        }

        std.debug.print("Generated smooth normals for {d} triangles\n", .{self.triangles.len});
    }
};

// Helper struct for using Vec3 as HashMap key
const Vec3Key = struct {
    x: u64,
    y: u64,
    z: u64,

    pub fn init(v: Vec3) Vec3Key {
        return Vec3Key{
            .x = @bitCast(@as(f64, v[0])),
            .y = @bitCast(@as(f64, v[1])),
            .z = @bitCast(@as(f64, v[2])),
        };
    }
};

fn accumulateNormal(map: *std.AutoHashMap(Vec3Key, Vec3), vertex: Vec3, normal: Vec3) !void {
    const key = Vec3Key.init(vertex);
    const existing = map.get(key) orelse Vec3{ 0, 0, 0 };
    try map.put(key, add(existing, normal));
}

fn rotatePointY(point: Vec3, cos_theta: f64, sin_theta: f64) Vec3 {
    // Y-axis rotation matrix: [cos 0 sin; 0 1 0; -sin 0 cos]
    return Vec3{
        point[0] * cos_theta + point[2] * sin_theta,
        point[1],
        -point[0] * sin_theta + point[2] * cos_theta,
    };
}

// ============================================================================
// Ray Color (Background)
// ============================================================================

/// What a ray sees when it hits nothing. The sky gradient lights every open
/// scene in the book; a closed room needs it gone, or light leaks in through
/// the wall the camera looks through.
const Background = union(enum) {
    sky,
    solid: Color,

    pub fn sample(self: Background, direction: Vec3) Color {
        return switch (self) {
            .sky => blk: {
                // Linear interpolation from white to blue based on height
                const unit_direction = unitVector(direction);
                const a = 0.5 * (unit_direction[1] + 1.0);
                const white = Color{ 1.0, 1.0, 1.0 };
                const blue = Color{ 0.5, 0.7, 1.0 };
                break :blk add(mul(white, 1.0 - a), mul(blue, a));
            },
            .solid => |color| color,
        };
    }
};

/// Everything a ray needs that does not change from ray to ray. Passing one
/// struct keeps the recursion signature from growing a parameter per feature.
const RenderContext = struct {
    world: BVH,
    background: Background = .sky,
    photon_map: ?*const PhotonMap = null,
    lights: []const Light = &.{},
    /// Hard ceiling on path length. Russian roulette ends nearly every path
    /// long before this, but a path through glass can keep total internal
    /// reflection going indefinitely, so the ceiling stays.
    max_depth: i32 = 50,
};

/// Bounces taken before Russian roulette is allowed to end a path. The first
/// few carry most of the light, and killing them is visible as noise exactly
/// where it is least welcome.
const roulette_min_bounces: i32 = 4;

fn rayColor(ctx: RenderContext, ray: Ray, rng: std.Random) Color {
    // A camera ray sees emitters directly: nothing has sampled them yet, and
    // it has lost nothing on the way in.
    //
    // The depth budget comes from the context rather than the caller: roulette
    // works out how deep a path is by subtracting what is left from it, and a
    // caller passing a different number would silently misjudge that.
    return rayColorInner(ctx, ray, ctx.max_depth, rng, true, Color{ 1, 1, 1 }, null);
}

/// Trace one deterministically weighted Fresnel lobe.  The lobe weight is
/// carried through Russian roulette and compensated on surviving paths, so
/// splitting the dielectric boundary does not change the expected radiance.
fn traceDielectricBranch(
    ctx: RenderContext,
    ray: Ray,
    depth: i32,
    rng: std.Random,
    count_emission: bool,
    throughput: Color,
    branch_weight: f64,
    stats: ?*PathStats,
) Color {
    var carried = mul(throughput, branch_weight);
    var compensated = mul(Color{ 1, 1, 1 }, branch_weight);

    if (ctx.max_depth - depth >= roulette_min_bounces) {
        const survival = @min(@max(@max(carried[0], carried[1]), carried[2]), 1.0);
        if (randomFloat(rng) >= survival) {
            if (stats) |s| s.roulette_killed = true;
            return Color{ 0, 0, 0 };
        }

        compensated = div(compensated, survival);
        carried = div(carried, survival);
    }

    const indirect = rayColorInner(ctx, ray, depth - 1, rng, count_emission, carried, stats);
    return mulVec(compensated, indirect);
}

/// `count_emission` says whether hitting a light should add its emission.
///
/// It must not, once the path has touched a diffuse surface. Two other
/// estimators already cover the light from there: direct sampling handles the
/// light seen straight from that surface, and the caustic map handles it seen
/// through glass or off metal. Letting the bounce count emission as well would
/// add both a second time — which is not only too bright but violently noisy,
/// since finding a small lamp by chance through a specular bounce is exactly
/// the rare, high-energy sample that shows up as a white speck.
///
/// So emission counts only while the path has been specular the whole way from
/// the camera: looking at the lamp, or at its reflection, or at it through
/// glass. Without a photon map nothing else covers specular paths, so there
/// they are counted and the renderer degrades to plain path tracing.
fn rayColorInner(
    ctx: RenderContext,
    ray: Ray,
    depth: i32,
    rng: std.Random,
    count_emission: bool,
    throughput: Color,
    stats: ?*PathStats,
) Color {
    // If we've exceeded the ray bounce limit, no more light is gathered
    if (depth <= 0) {
        if (stats) |s| s.exhausted = true;
        return Color{ 0, 0, 0 };
    }

    var rec: HitRecord = undefined;

    if (ctx.world.hit(ray, Interval{ .min = 0.001, .max = std.math.inf(f64) }, &rec)) {
        var scattered: Ray = undefined;
        var attenuation: Color = undefined;

        if (stats) |s| s.record(rec, ctx.max_depth - depth);

        const emitted = if (count_emission) rec.material.emitted(rec.front_face) else Color{ 0, 0, 0 };

        var direct = Color{ 0, 0, 0 };
        var caustics_contribution = Color{ 0, 0, 0 };

        if (rec.material.material_type == .lambertian) {
            for (ctx.lights) |light| {
                direct = add(direct, light.sampleDirect(
                    ctx.world,
                    rec.point,
                    rec.normal,
                    rec.material.albedo,
                    rng,
                ));
            }

            if (ctx.photon_map) |map| {
                // The map holds LS+D photons only, so this adds the caustics the
                // recursive estimate below cannot find, and nothing it can.
                caustics_contribution = map.estimateRadiance(
                    rec.point,
                    rec.normal,
                    rec.material.albedo,
                    caustic_gather_radius,
                );
            }
        }

        const local = add(add(emitted, direct), caustics_contribution);

        if (rec.material.material_type == .dielectric) {
            // Resolve a glass boundary by evaluating both Fresnel lobes instead
            // of randomly choosing one.  R and 1-R are complementary delta-lobe
            // weights, so this is an unbiased variance reduction: no roulette
            // can discard one of the lobes and no energy is clamped or removed.
            const unit_direction = unitVector(ray.direction);
            const ri = if (rec.geometric_front_face)
                (1.0 / rec.material.refraction_index)
            else
                rec.material.refraction_index;
            const split = splitAtDielectric(unit_direction, rec.geometric_normal, ri);

            const bounce_counts_emission = if (ctx.photon_map == null)
                true
            else
                count_emission;

            var result = Color{ 0, 0, 0 };

            if (split.reflectance > 0.0) {
                if (stats) |s| s.recordScatter(rec, Ray.init(rec.point, split.reflected.direction), split.reflectance);
                const reflected_ray = Ray.init(rec.point, split.reflected.direction);
                result = add(result, traceDielectricBranch(
                    ctx,
                    reflected_ray,
                    depth,
                    rng,
                    bounce_counts_emission,
                    throughput,
                    split.reflectance,
                    stats,
                ));
            }

            if (split.transmittance > 0.0) {
                if (stats) |s| s.recordScatter(rec, Ray.init(rec.point, split.transmitted.direction), split.transmittance);
                const transmitted_ray = Ray.init(rec.point, split.transmitted.direction);
                result = add(result, traceDielectricBranch(
                    ctx,
                    transmitted_ray,
                    depth,
                    rng,
                    bounce_counts_emission,
                    throughput,
                    split.transmittance,
                    stats,
                ));
            }

            return add(local, result);
        }

        if (rec.material.scatter(ray, rec, &attenuation, &scattered, rng)) {
            if (stats) |s| s.recordScatter(rec, scattered, 1.0);
            const bounce_counts_emission = if (!isSpecular(rec.material.material_type))
                // Direct sampling covered the light here, and the caustic map
                // covers it arriving through anything specular further on.
                false
            else if (ctx.photon_map == null)
                // No caustic map: plain path tracing, where the bounce landing
                // on a light is the only way that light ever arrives.
                true
            else
                count_emission;

            // Russian roulette. A path that has already given up most of its
            // energy contributes almost nothing however far it goes, but costs
            // the same as one that has just left the camera. Ending it early
            // and dividing the survivors by the odds of surviving leaves the
            // average untouched.
            //
            // The survival odds are the throughput itself, and nothing caps
            // them below 1. A path that has lost nothing is therefore never
            // killed -- which matters most for glass, where two things coincide
            // badly. Glass absorbs none of the light, so killing it discards a
            // sample at full strength; and glass gathers nothing locally, so
            // the discarded sample is not merely dim but black. Rolling against
            // a ceiling of 0.95 ended a quarter of the paths through the glass
            // dragon that way, and every one of them was a black pixel among
            // lit ones.
            //
            // What stops a lossless path instead is `max_depth`, which is there
            // for exactly this: total internal reflection can otherwise bounce
            // around inside a solid forever.
            var carried = mulVec(throughput, attenuation);
            var compensated = attenuation;

            if (ctx.max_depth - depth >= roulette_min_bounces) {
                const survival = @min(@max(@max(carried[0], carried[1]), carried[2]), 1.0);
                if (randomFloat(rng) >= survival) {
                    if (stats) |s| s.roulette_killed = true;
                    return local;
                }

                compensated = div(attenuation, survival);
                carried = div(carried, survival);
            }

            const indirect = rayColorInner(ctx, scattered, depth - 1, rng, bounce_counts_emission, carried, stats);
            return add(local, mulVec(compensated, indirect));
        }
        if (stats) |s| s.recordScatter(rec, null, 1.0);
        return local;
    }

    if (stats) |s| s.escaped = true;
    return ctx.background.sample(ray.direction);
}

/// Process a surface already found by a packet traversal. This is the scalar
/// continuation of a lane after its primary hit was discovered in the packet
/// path; subsequent bounces still return to `rayColorInner` until a packet
/// packet stage is added for the full path.
fn rayColorFromHit(
    ctx: RenderContext,
    ray: Ray,
    rec: HitRecord,
    depth: i32,
    rng: std.Random,
    count_emission: bool,
    throughput: Color,
    stats: ?*PathStats,
) Color {
    var scattered: Ray = undefined;
    var attenuation: Color = undefined;

    if (stats) |s| s.record(rec, ctx.max_depth - depth);

    const emitted = if (count_emission) rec.material.emitted(rec.front_face) else Color{ 0, 0, 0 };

    var direct = Color{ 0, 0, 0 };
    var caustics_contribution = Color{ 0, 0, 0 };

    if (rec.material.material_type == .lambertian) {
        for (ctx.lights) |light| {
            direct = add(direct, light.sampleDirect(
                ctx.world,
                rec.point,
                rec.normal,
                rec.material.albedo,
                rng,
            ));
        }

        if (ctx.photon_map) |map| {
            caustics_contribution = map.estimateRadiance(
                rec.point,
                rec.normal,
                rec.material.albedo,
                caustic_gather_radius,
            );
        }
    }

    const local = add(add(emitted, direct), caustics_contribution);

    if (rec.material.material_type == .dielectric) {
        const unit_direction = unitVector(ray.direction);
        const ri = if (rec.geometric_front_face)
            (1.0 / rec.material.refraction_index)
        else
            rec.material.refraction_index;
        const split = splitAtDielectric(unit_direction, rec.geometric_normal, ri);

        const bounce_counts_emission = if (ctx.photon_map == null)
            true
        else
            count_emission;

        var result = Color{ 0, 0, 0 };

        if (split.reflectance > 0.0) {
            if (stats) |s| s.recordScatter(rec, Ray.init(rec.point, split.reflected.direction), split.reflectance);
            result = add(result, traceDielectricBranch(
                ctx,
                Ray.init(rec.point, split.reflected.direction),
                depth,
                rng,
                bounce_counts_emission,
                throughput,
                split.reflectance,
                stats,
            ));
        }

        if (split.transmittance > 0.0) {
            if (stats) |s| s.recordScatter(rec, Ray.init(rec.point, split.transmitted.direction), split.transmittance);
            result = add(result, traceDielectricBranch(
                ctx,
                Ray.init(rec.point, split.transmitted.direction),
                depth,
                rng,
                bounce_counts_emission,
                throughput,
                split.transmittance,
                stats,
            ));
        }

        return add(local, result);
    }

    if (rec.material.scatter(ray, rec, &attenuation, &scattered, rng)) {
        if (stats) |s| s.recordScatter(rec, scattered, 1.0);
        const bounce_counts_emission = if (!isSpecular(rec.material.material_type))
            false
        else if (ctx.photon_map == null)
            true
        else
            count_emission;

        var carried = mulVec(throughput, attenuation);
        var compensated = attenuation;

        if (ctx.max_depth - depth >= roulette_min_bounces) {
            const survival = @min(@max(@max(carried[0], carried[1]), carried[2]), 1.0);
            if (randomFloat(rng) >= survival) {
                if (stats) |s| s.roulette_killed = true;
                return local;
            }

            compensated = div(attenuation, survival);
            carried = div(carried, survival);
        }

        const indirect = rayColorInner(ctx, scattered, depth - 1, rng, bounce_counts_emission, carried, stats);
        return add(local, mulVec(compensated, indirect));
    }

    if (stats) |s| s.recordScatter(rec, null, 1.0);
    return local;
}

/// Trace four primary camera rays together through the BVH, then continue each
/// active lane with the existing scalar path tracer. This is an opt-in first
/// stage of ray packets; it preserves the old scalar continuation algorithm.
fn rayColorPacketPrimary4(ctx: RenderContext, packet: RayPacket4, rng: std.Random) [4]Color {
    var result: [4]Color = .{ Color{ 0, 0, 0 }, Color{ 0, 0, 0 }, Color{ 0, 0, 0 }, Color{ 0, 0, 0 } };
    const packet_hit = ctx.world.hitPacket4(packet, Interval{ .min = 0.001, .max = std.math.inf(f64) });

    for (0..4) |lane| {
        if (!packet.isLaneActive(lane)) continue;
        const ray = packet.getLane(lane);
        if ((packet_hit.hit_mask & (@as(u32, 1) << @intCast(lane))) != 0) {
            result[lane] = rayColorFromHit(
                ctx,
                ray,
                packet_hit.records[lane],
                ctx.max_depth,
                rng,
                true,
                Color{ 1, 1, 1 },
                null,
            );
        } else {
            result[lane] = ctx.background.sample(ray.direction);
        }
    }

    return result;
}

// ============================================================================
// Diagnostics
// ============================================================================

/// One surface a probed path touched. Only filled in for `--probe`, which
/// follows a handful of paths through a single pixel and prints them.
const TraceEntry = struct {
    t: f64,
    material: MaterialType,
    /// Which side the shading normal says the ray arrived on.
    front_face: bool,
    /// Which side the triangle itself says. When these differ, the shading
    /// normal disagrees with the surface; dielectric scattering does not use
    /// the shading side.
    geometric_front_face: bool,
    /// Agreement between the shading and geometric normals, as their cosine.
    /// 1.0 is a flat-shaded or otherwise agreeing hit; lower values are only a
    /// normal-disagreement diagnostic, not evidence that dielectric scattering
    /// used the shading normal.
    normal_agreement: f64,
    /// Whether the scattered ray crossed to the far side of the surface. For
    /// glass this separates transmission from reflection, and it is measured
    /// against the geometric normal, so it reports what really happened rather
    /// than what the shading normal intended.
    transmitted: bool,
    scattered: bool,
    /// Deterministic Fresnel weight for a dielectric split; ordinary scatter
    /// samples use 1.0.
    fresnel_weight: f64,
};

const trace_capacity = 64;

const Trace = struct {
    entries: [trace_capacity]TraceEntry = undefined,
    len: usize = 0,

    fn push(self: *Trace, entry: TraceEntry) void {
        if (self.len >= trace_capacity) return;
        self.entries[self.len] = entry;
        self.len += 1;
    }
};

/// What one camera branch tree did, recorded while the ordinary renderer traces it.
/// With dielectric splitting, counters and trace entries aggregate every
/// reflected/transmitted branch belonging to the camera sample; they do not
/// describe one independent path.
///
/// The debug views run the real `rayColorInner` with one of these attached
/// rather than a simplified copy of it. A second implementation would answer
/// questions about itself, which is exactly the wrong thing for a tool whose
/// job is to explain what the renderer is doing.
const PathStats = struct {
    /// Surfaces struck before the path ended.
    bounces: u32 = 0,
    /// The path ran out of `max_depth` and returned black.
    exhausted: bool = false,
    /// Russian roulette ended the path.
    roulette_killed: bool = false,
    /// The path left the scene and took the background colour.
    escaped: bool = false,

    /// Hits where the interpolated shading normal and the triangle's own normal
    /// disagreed about which side of the surface the ray arrived on.
    ///
    /// This is a diagnostic for disagreement between the two normals. Current
    /// dielectric scattering uses the geometric side and does not derive IOR
    /// from this shading-normal result.
    normal_flips: u32 = 0,
    /// Of those, how many were on a dielectric surface.
    dielectric_normal_flips: u32 = 0,

    /// Details of the first surface the camera ray met, for the views that ask
    /// about visible geometry rather than about the path as a whole.
    first_hit: bool = false,
    first_normal: Vec3 = Vec3{ 0, 0, 0 },
    first_geometric_normal: Vec3 = Vec3{ 0, 0, 0 },
    first_material: MaterialType = .lambertian,
    first_t: f64 = 0,

    /// Set only by `--probe`, which wants the whole path rather than a summary.
    trace: ?*Trace = null,

    fn record(self: *PathStats, rec: HitRecord, bounce_index: i32) void {
        self.bounces += 1;

        if (rec.front_face != rec.geometric_front_face) {
            self.normal_flips += 1;
            if (rec.material.material_type == .dielectric) self.dielectric_normal_flips += 1;
        }

        if (bounce_index == 0) {
            self.first_hit = true;
            self.first_normal = rec.normal;
            self.first_geometric_normal = rec.geometric_normal;
            self.first_material = rec.material.material_type;
            self.first_t = rec.t;
        }
    }

    /// Called after `scatter`, which is the first point at which the outgoing
    /// direction is known.
    fn recordScatter(self: *PathStats, rec: HitRecord, scattered: ?Ray, fresnel_weight: f64) void {
        const trace = self.trace orelse return;
        trace.push(TraceEntry{
            .t = rec.t,
            .material = rec.material.material_type,
            .front_face = rec.front_face,
            .geometric_front_face = rec.geometric_front_face,
            .normal_agreement = dot(rec.normal, rec.geometric_normal),
            .transmitted = if (scattered) |s| dot(s.direction, rec.geometric_normal) < 0 else false,
            .scattered = scattered != null,
            .fresnel_weight = fresnel_weight,
        });
    }
};

/// False-colour renders that answer one question each about a scene.
///
/// Selected with `--debug=<name>`; `off` is the ordinary render.
const DebugView = enum {
    off,
    /// Shading normal of the first surface hit, as (n+1)/2.
    normals,
    /// The same for the triangle's own normal. Held against `normals`, this
    /// shows how far interpolation is bending the surface.
    geometric_normals,
    /// Red where a hit had the two normals disagreeing about which side the ray
    /// came from, brightest where it happened on glass. It diagnoses normal
    /// disagreement rather than claiming the current dielectric path used it.
    normal_flip,
    /// How many surfaces the path touched, black through blue to red, saturating
    /// at `max_depth`.
    bounces,
    /// Red where the path hit the depth ceiling and returned black, green where
    /// Russian roulette ended it, blue where it left the scene.
    termination,
    /// Material of the first surface hit: glass blue, metal yellow, matte grey,
    /// emitters white. Confirms what the camera is actually looking at.
    material,
    /// Relative standard deviation of the samples in each pixel, heat-mapped.
    /// This is the direct measure of speckle: an estimator whose samples
    /// disagree wildly is exactly what salt-and-pepper noise looks like.
    variance,
    /// How much the brightest single sample outweighs the pixel's mean.
    /// Red means one rare sample is carrying the pixel -- a firefly.
    firefly,

    fn parse(name: []const u8) ?DebugView {
        inline for (@typeInfo(DebugView).@"enum".fields) |field| {
            // Enum names use '_' where the command line reads better with '-'.
            const cli_name = comptime blk: {
                var buf: [field.name.len]u8 = undefined;
                for (field.name, 0..) |c, i| buf[i] = if (c == '_') '-' else c;
                const frozen = buf;
                break :blk &frozen;
            };
            if (std.mem.eql(u8, name, cli_name)) return @field(DebugView, field.name);
        }
        return null;
    }

    /// Debug output is data, not a photograph: gamma would bend the numbers the
    /// view exists to report.
    fn wantsGamma(self: DebugView) bool {
        return self == .off;
    }

    /// Whether the view describes the pixel's whole set of samples rather than
    /// one path. Those cannot be averaged sample by sample like the others.
    fn isPerPixel(self: DebugView) bool {
        return switch (self) {
            .variance, .firefly => true,
            else => false,
        };
    }
};

fn normalToColor(n: Vec3) Color {
    return mul(add(n, Vec3{ 1, 1, 1 }), 0.5);
}

/// Black -> blue -> cyan -> yellow -> red as `t` runs 0..1.
fn heatColor(t: f64) Color {
    const x = std.math.clamp(t, 0.0, 1.0);
    return Color{
        std.math.clamp(2.0 * x - 0.8, 0.0, 1.0),
        std.math.clamp(1.4 * x, 0.0, 1.0) * std.math.clamp(2.0 - 2.0 * x, 0.0, 1.0),
        std.math.clamp(1.5 - 3.0 * x, 0.0, 1.0) * std.math.clamp(4.0 * x, 0.0, 1.0),
    };
}

fn luminance(c: Color) f64 {
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
}

/// One sample of a per-path debug view, in the same units the ordinary renderer
/// works in: the caller averages over samples and writes it out unchanged.
fn debugColor(ctx: RenderContext, ray: Ray, rng: std.Random, view: DebugView) Color {
    var stats = PathStats{};
    const radiance = rayColorInner(ctx, ray, ctx.max_depth, rng, true, Color{ 1, 1, 1 }, &stats);

    return switch (view) {
        .off => radiance,

        .normals => if (stats.first_hit) normalToColor(stats.first_normal) else Color{ 0, 0, 0 },
        .geometric_normals => if (stats.first_hit) normalToColor(stats.first_geometric_normal) else Color{ 0, 0, 0 },

        .normal_flip => blk: {
            if (stats.dielectric_normal_flips > 0) break :blk Color{ 1, 0, 0 };
            if (stats.normal_flips > 0) break :blk Color{ 0.35, 0.15, 0 };
            break :blk if (stats.first_hit) Color{ 0.06, 0.06, 0.08 } else Color{ 0, 0, 0 };
        },

        .bounces => heatColor(@as(f64, @floatFromInt(stats.bounces)) / @as(f64, @floatFromInt(ctx.max_depth))),

        .termination => blk: {
            if (stats.exhausted) break :blk Color{ 1, 0, 0 };
            if (stats.roulette_killed) break :blk Color{ 0, 1, 0 };
            if (stats.escaped) break :blk Color{ 0, 0.1, 1 };
            break :blk Color{ 0.1, 0.1, 0.1 };
        },

        .material => blk: {
            if (!stats.first_hit) break :blk Color{ 0, 0, 0 };
            break :blk switch (stats.first_material) {
                .dielectric => Color{ 0.1, 0.4, 1.0 },
                .metal => Color{ 1.0, 0.85, 0.1 },
                .lambertian => Color{ 0.35, 0.35, 0.35 },
                .diffuse_light => Color{ 1, 1, 1 },
            };
        },

        // Handled a whole pixel at a time by renderPixel, which is the only
        // place the samples exist together.
        .variance, .firefly => unreachable,
    };
}

/// Everything one pixel's samples said, for the views that ask about the
/// estimator rather than about a path.
const SampleSpread = struct {
    count: u32 = 0,
    sum: f64 = 0,
    sum_squares: f64 = 0,
    max: f64 = 0,

    fn add(self: *SampleSpread, radiance: Color) void {
        const l = @max(luminance(radiance), 0.0);
        self.count += 1;
        self.sum += l;
        self.sum_squares += l * l;
        self.max = @max(self.max, l);
    }

    fn mean(self: SampleSpread) f64 {
        return if (self.count == 0) 0 else self.sum / @as(f64, @floatFromInt(self.count));
    }

    /// Standard deviation divided by the mean. Scale-free, so a dim pixel and a
    /// bright one are judged by how much their samples disagree rather than by
    /// how much light they carry.
    fn relativeDeviation(self: SampleSpread) f64 {
        const m = self.mean();
        if (self.count == 0 or m <= 0) return 0;
        const variance = @max(self.sum_squares / @as(f64, @floatFromInt(self.count)) - m * m, 0.0);
        return @sqrt(variance) / m;
    }

    /// How far the brightest sample stands above the mean. One sample carrying
    /// the pixel gives a ratio near the sample count.
    fn peakRatio(self: SampleSpread) f64 {
        const m = self.mean();
        return if (m <= 0) 0 else self.max / m;
    }
};

/// Runtime controls for variance-aware per-pixel antialiasing.
///
/// Adaptive sampling is opt-in: fixed rendering never consults this struct.
const AdaptiveValidationError = enum {
    zero_minimum,
    minimum_above_fixed_budget,
    maximum_above_fixed_budget,
    maximum_below_minimum,
    negative_threshold,
    non_finite_threshold,
};

const AdaptiveSampling = struct {
    enabled: bool,
    minimum: u32,
    maximum: u32,
    threshold: f64,

    fn validationError(self: AdaptiveSampling, fixed_budget: u32) ?AdaptiveValidationError {
        if (self.minimum == 0) return .zero_minimum;
        if (self.minimum > fixed_budget) return .minimum_above_fixed_budget;
        if (self.maximum > fixed_budget) return .maximum_above_fixed_budget;
        if (self.maximum < self.minimum) return .maximum_below_minimum;
        if (!std.math.isFinite(self.threshold)) return .non_finite_threshold;
        if (self.threshold < 0) return .negative_threshold;
        return null;
    }

    fn isValid(self: AdaptiveSampling, fixed_budget: u32) bool {
        return self.validationError(fixed_budget) == null;
    }

    /// Stop once the requested minimum is reached and the relative luminance
    /// deviation is at or below the threshold, or once the maximum is reached.
    fn shouldContinue(self: AdaptiveSampling, spread: SampleSpread) bool {
        if (spread.count < self.minimum) return true;
        if (spread.count >= self.maximum) return false;
        return spread.relativeDeviation() > self.threshold;
    }
};

const RenderedPixel = struct {
    color: Color,
    samples: u32,
};

/// Convert accumulated pixel radiance to the average represented by its
/// sample count. Fixed and adaptive pixels intentionally use the same scale;
/// adaptive pixels carry the count of the samples that actually were traced.
fn averageRenderedPixel(rendered: RenderedPixel) Color {
    if (rendered.samples == 0) return Color{ 0, 0, 0 };
    return div(rendered.color, @as(f64, @floatFromInt(rendered.samples)));
}

/// Totals shared by the human and JSON probe summaries. Computing these once
/// prevents the two formats from drifting as diagnostics are changed.
const ProbeTotals = struct {
    sample_count: u32,
    mean_radiance: f64,
    max_radiance: f64,
    relative_deviation: f64,
    peak_to_mean_ratio: f64,
    firefly_outlier_count: u32,
    roulette_termination_count: u32,
    roulette_killed_black_count: u32,
    depth_termination_count: u32,
    normal_disagreement_count: u32,

    fn fromSpread(
        spread: SampleSpread,
        outliers: u32,
        killed: u32,
        killed_black: u32,
        exhausted: u32,
        normal_disagreements: u32,
    ) ProbeTotals {
        return .{
            .sample_count = spread.count,
            .mean_radiance = spread.mean(),
            .max_radiance = spread.max,
            .relative_deviation = spread.relativeDeviation(),
            .peak_to_mean_ratio = spread.peakRatio(),
            .firefly_outlier_count = outliers,
            .roulette_termination_count = killed,
            .roulette_killed_black_count = killed_black,
            .depth_termination_count = exhausted,
            .normal_disagreement_count = normal_disagreements,
        };
    }
};

const ProbeNormalFields = struct {
    shading_front_face: []const u8,
    geometric_front_face: []const u8,
    normal_agreement: []const u8,
};

const ProbeSurface = struct {
    t: f64,
    material: []const u8,
    kind: []const u8,
    /// True for the side selected by the interpolated shading normal.
    shading_front_face: bool,
    /// True for the side selected by the triangle's geometric normal.
    geometric_front_face: bool,
    /// Cosine between shading and geometric normals; 1.0 means agreement.
    normal_agreement: f64,
    /// Whether the outgoing ray crossed relative to the geometric normal.
    transmitted: bool,
    scattered: bool,
};

const ProbeSample = struct {
    index: u32,
    bounces: u32,
    radiance: f64,
    ending: []const u8,
    outlier: bool,
    trace_surfaces: []const ProbeSurface,
};

const ProbeReport = struct {
    pixel: struct { x: u32, y: u32 },
    sample_count: u32,
    mean_radiance: f64,
    max_radiance: f64,
    relative_deviation: f64,
    peak_to_mean_ratio: f64,
    firefly_outlier_count: u32,
    roulette_termination_count: u32,
    roulette_killed_black_count: u32,
    depth_termination_count: u32,
    normal_disagreement_count: u32,
    normal_disagreement_scope: []const u8,
    normal_fields: ProbeNormalFields,
    samples: []const ProbeSample,
};

fn probeEnding(stats: PathStats) []const u8 {
    if (stats.exhausted) return "depth_exhausted";
    if (stats.roulette_killed) return "roulette";
    if (stats.escaped) return "escaped_to_background";
    return "absorbed";
}

/// Render one pixel, in whichever view was asked for.
///
/// Returns the value already multiplied by the count used for this pixel,
/// because the writer divides by that count: the per-pixel views have no
/// per-sample value to average, so they pre-multiply to come out unchanged.
fn renderPixel(
    ctx: RenderContext,
    camera: Camera,
    x: u32,
    y: u32,
    samples_per_pixel: u32,
    rng: std.Random,
    view: DebugView,
    adaptive: AdaptiveSampling,
) RenderedPixel {
    if (!adaptive.enabled) {
        const samples: f64 = @floatFromInt(samples_per_pixel);

        if (view.isPerPixel()) {
            var spread = SampleSpread{};
            var sample: u32 = 0;
            while (sample < samples_per_pixel) : (sample += 1) {
                spread.add(rayColor(ctx, camera.getRay(x, y, rng), rng));
            }

            const value = switch (view) {
                // Anything above 1.0 means the samples disagree by more than their
                // own average, which is already hopeless; 2.0 keeps some headroom.
                .variance => heatColor(spread.relativeDeviation() / 2.0),
                // Scaled against the sample count: red means a single sample is
                // supplying most of the pixel.
                .firefly => heatColor(spread.peakRatio() / samples),
                else => unreachable,
            };
            return .{ .color = mul(value, samples), .samples = samples_per_pixel };
        }

        var accumulated = Color{ 0, 0, 0 };
        var sample: u32 = 0;
        while (sample < samples_per_pixel) : (sample += 1) {
            const ray = camera.getRay(x, y, rng);
            accumulated = add(accumulated, switch (view) {
                .off => rayColor(ctx, ray, rng),
                else => debugColor(ctx, ray, rng, view),
            });
        }
        return .{ .color = accumulated, .samples = samples_per_pixel };
    }

    var spread = SampleSpread{};
    var accumulated = Color{ 0, 0, 0 };
    var count: u32 = 0;
    while (count < adaptive.maximum) : (count += 1) {
        const ray = camera.getRay(x, y, rng);
        const sample_color = if (view.isPerPixel())
            rayColor(ctx, ray, rng)
        else switch (view) {
            .off => rayColor(ctx, ray, rng),
            else => debugColor(ctx, ray, rng, view),
        };

        spread.add(sample_color);
        if (!view.isPerPixel()) {
            accumulated = add(accumulated, sample_color);
        }

        if (!adaptive.shouldContinue(spread)) break;
    }

    if (view.isPerPixel()) {
        const samples: f64 = @floatFromInt(spread.count);
        const value = switch (view) {
            .variance => heatColor(spread.relativeDeviation() / 2.0),
            .firefly => heatColor(spread.peakRatio() / samples),
            else => unreachable,
        };
        return .{ .color = mul(value, spread.count), .samples = spread.count };
    }

    return .{ .color = accumulated, .samples = spread.count };
}

/// Render four fixed ordinary pixels with a single 4-lane camera ray packet.
/// This is opt-in; adaptive modes and diagnostic views keep the scalar path.
fn renderPixelPacket4Fixed(
    ctx: RenderContext,
    camera: Camera,
    x: u32,
    y: u32,
    samples_per_pixel: u32,
    rng: std.Random,
) [4]RenderedPixel {
    var accumulated: [4]Color = .{ Color{ 0, 0, 0 }, Color{ 0, 0, 0 }, Color{ 0, 0, 0 }, Color{ 0, 0, 0 } };

    var sample: u32 = 0;
    while (sample < samples_per_pixel) : (sample += 1) {
        var rays: [4]Ray = undefined;
        for (0..4) |lane| {
            rays[lane] = camera.getRay(x + @as(u32, @intCast(lane)), y, rng);
        }

        const packet = RayPacket4.init(rays);
        const colors = rayColorPacketPrimary4(ctx, packet, rng);
        for (0..4) |lane| {
            accumulated[lane] = add(accumulated[lane], colors[lane]);
        }
    }

    var result: [4]RenderedPixel = undefined;
    for (0..4) |lane| {
        result[lane] = .{ .color = accumulated[lane], .samples = samples_per_pixel };
    }
    return result;
}

/// Follow a few paths through one pixel and print each surface they touched.
///
/// The views show where a problem is; this shows what the renderer did there.
/// It answers, for a single pixel, the questions the images can only hint at:
/// whether a bright sample came from the lamp or from the floor, whether glass
/// transmitted or reflected, and how the shading normal agreed with the
/// geometric surface underneath it.
///
/// Paths are printed in full up to `verbose_samples`, because a wall of them
/// stops being readable; the rest are still traced, so the summary at the end
/// describes the estimator rather than a sample of it. Any path far brighter
/// than the pixel's mean is printed however late it turns up: those are the
/// fireflies, and finding one is usually the point of probing at all.
fn probePixel(
    allocator: std.mem.Allocator,
    io: std.Io,
    ctx: RenderContext,
    camera: Camera,
    x: u32,
    y: u32,
    samples: u32,
    format: ProbeFormat,
    rng: std.Random,
) !void {
    const verbose_samples = 12;

    var spread = SampleSpread{};
    var flipped_samples: u32 = 0;
    var outliers: u32 = 0;
    var killed: u32 = 0;
    var killed_black: u32 = 0;
    var exhausted: u32 = 0;

    var json_samples: ?[]ProbeSample = null;
    var json_items_initialized: u32 = 0;
    if (format == .json) {
        json_samples = try allocator.alloc(ProbeSample, samples);
    }
    defer if (json_samples) |items| {
        for (items[0..json_items_initialized]) |item| allocator.free(item.trace_surfaces);
        allocator.free(items);
    };

    if (format == .human) {
        std.debug.print("\nAGGREGATE BRANCH-TREE PROBE: pixel ({d}, {d}) with {d} samples (dielectric branches are summed)\n", .{ x, y, samples });
    }

    var sample: u32 = 0;
    while (sample < samples) : (sample += 1) {
        var trace = Trace{};
        var stats = PathStats{ .trace = &trace };
        const radiance = rayColorInner(ctx, camera.getRay(x, y, rng), ctx.max_depth, rng, true, Color{ 1, 1, 1 }, &stats);
        if (stats.dielectric_normal_flips > 0) flipped_samples += 1;
        if (stats.exhausted) exhausted += 1;
        if (stats.roulette_killed) {
            killed += 1;
            if (luminance(radiance) <= 0.0) killed_black += 1;
        }

        const l = luminance(radiance);
        const outlier = spread.count > 4 and l > 10.0 * spread.mean();
        if (outlier) outliers += 1;
        spread.add(radiance);

        if (format == .json) {
            const surfaces = try allocator.alloc(ProbeSurface, trace.len);
            for (trace.entries[0..trace.len], surfaces) |e, *surface| {
                const kind = if (!e.scattered)
                    "absorbed"
                else if (e.material != .dielectric)
                    "scattered"
                else if (e.transmitted)
                    "refracted"
                else
                    "reflected";
                surface.* = .{
                    .t = e.t,
                    .material = @tagName(e.material),
                    .kind = kind,
                    .shading_front_face = e.front_face,
                    .geometric_front_face = e.geometric_front_face,
                    .normal_agreement = e.normal_agreement,
                    .transmitted = e.transmitted,
                    .scattered = e.scattered,
                };
            }
            json_samples.?[sample] = .{
                .index = sample,
                .bounces = stats.bounces,
                .radiance = l,
                .ending = probeEnding(stats),
                .outlier = outlier,
                .trace_surfaces = surfaces,
            };
            json_items_initialized = sample + 1;
        } else {
            if (sample >= verbose_samples and !outlier) continue;

            const ending_value = probeEnding(stats);
            const ending = if (std.mem.eql(u8, ending_value, "depth_exhausted"))
                "depth exhausted"
            else if (std.mem.eql(u8, ending_value, "roulette"))
                "roulette"
            else if (std.mem.eql(u8, ending_value, "escaped_to_background"))
                "escaped to background"
            else
                "absorbed";

            std.debug.print(
                "  sample {d:>3}: L={d:>9.3}  bounces={d:>3}  {s}{s}\n",
                .{ sample, l, stats.bounces, ending, if (outlier) "   *** FIREFLY ***" else "" },
            );

            for (trace.entries[0..trace.len], 0..) |e, i| {
                const kind = if (!e.scattered)
                    "absorbed"
                else if (e.material != .dielectric)
                    "scattered"
                else if (e.transmitted)
                    "refracted"
                else
                    "reflected";

                const flag = if (e.front_face != e.geometric_front_face) "  <-- NORMAL FLIP" else "";

                std.debug.print(
                    "      [{d:>2}] {s:<13} t={d:>8.4} {s:<9} entering={:<5} n.ng={d:>6.3}",
                    .{ i, @tagName(e.material), e.t, kind, e.geometric_front_face, e.normal_agreement },
                );
                if (e.material == .dielectric) {
                    std.debug.print(" F={d:.3}", .{e.fresnel_weight});
                }
                std.debug.print("{s}\n", .{flag});
            }
        }
    }

    const totals = ProbeTotals.fromSpread(spread, outliers, killed, killed_black, exhausted, flipped_samples);

    if (format == .human) {
        std.debug.print("\n  aggregate branch-tree totals:\n", .{});
        std.debug.print(
            "  mean L={d:.4}  max L={d:.4}  peak/mean={d:.1}x  relative deviation={d:.2}\n",
            .{ totals.mean_radiance, totals.max_radiance, totals.peak_to_mean_ratio, totals.relative_deviation },
        );
        std.debug.print("  samples more than 10x the running mean: {d}/{d}\n", .{ totals.firefly_outlier_count, totals.sample_count });
        std.debug.print(
            "  ended by roulette: {d}/{d} ({d} of them returning pure black)\n",
            .{ totals.roulette_termination_count, totals.sample_count, totals.roulette_killed_black_count },
        );
        std.debug.print("  ended by hitting the depth ceiling: {d}/{d}\n", .{ totals.depth_termination_count, totals.sample_count });
        std.debug.print("  samples with a normal flip on glass: {d}/{d}\n\n", .{ totals.normal_disagreement_count, totals.sample_count });
        return;
    }

    const report = ProbeReport{
        .pixel = .{ .x = x, .y = y },
        .sample_count = totals.sample_count,
        .mean_radiance = totals.mean_radiance,
        .max_radiance = totals.max_radiance,
        .relative_deviation = totals.relative_deviation,
        .peak_to_mean_ratio = totals.peak_to_mean_ratio,
        .firefly_outlier_count = totals.firefly_outlier_count,
        .roulette_termination_count = totals.roulette_termination_count,
        .roulette_killed_black_count = totals.roulette_killed_black_count,
        .depth_termination_count = totals.depth_termination_count,
        .normal_disagreement_count = totals.normal_disagreement_count,
        .normal_disagreement_scope = "samples with a dielectric hit whose interpolated shading normal disagrees about front face with the triangle geometric normal",
        .normal_fields = .{
            .shading_front_face = "interpolated surface shading normal side facing the incoming ray",
            .geometric_front_face = "triangle geometric normal side facing the incoming ray; used by dielectric scattering",
            .normal_agreement = "dot(shading_normal, geometric_normal); 1.0 means agreement",
        },
        .samples = json_samples orelse &.{},
    };

    var stdout_buffer: [4096]u8 = undefined;
    var stdout_writer = std.Io.File.stdout().writer(io, &stdout_buffer);
    const stdout = &stdout_writer.interface;
    try std.json.Stringify.value(report, .{ .whitespace = .indent_2 }, stdout);
    try stdout.writeByte('\n');
    try stdout.flush();
}

// ============================================================================
// Camera
// ============================================================================

fn probeInBounds(camera: Camera, x: u32, y: u32) !void {
    if (x >= camera.image_width or y >= camera.image_height) {
        std.debug.print(
            "Error: probe coordinate ({d}, {d}) is out of range; image is {d}x{d} pixels (valid x < {d}, y < {d})\n",
            .{ x, y, camera.image_width, camera.image_height, camera.image_width, camera.image_height },
        );
        return error.ProbeOutOfBounds;
    }
}

const Camera = struct {
    image_width: u32,
    image_height: u32,
    center: Point3,
    pixel00_loc: Point3,
    pixel_delta_u: Vec3,
    pixel_delta_v: Vec3,
    defocus_disk_u: Vec3,
    defocus_disk_v: Vec3,
    defocus_angle: f64,

    pub fn init(
        lookfrom: Point3,
        lookat: Point3,
        vup: Vec3,
        vfov: f64, // Vertical field of view in degrees
        aspect_ratio: f64,
        image_width: u32,
        defocus_angle: f64, // Variation angle of rays through each pixel
        focus_dist: f64, // Distance from camera lookfrom point to plane of perfect focus
    ) Camera {
        const image_height = @max(1, @as(u32, @intFromFloat(@as(f64, @floatFromInt(image_width)) / aspect_ratio)));

        const theta = degreesToRadians(vfov);
        const h = @tan(theta / 2.0);
        const viewport_height = 2.0 * h * focus_dist;
        const viewport_width = viewport_height * (@as(f64, @floatFromInt(image_width)) / @as(f64, @floatFromInt(image_height)));

        // Calculate camera basis vectors
        const w = unitVector(sub(lookfrom, lookat));
        const u = unitVector(cross(vup, w));
        const v = cross(w, u);

        const center = lookfrom;

        // Calculate the vectors across the horizontal and down the vertical viewport edges
        const viewport_u = mul(u, viewport_width);
        const viewport_v = mul(neg(v), viewport_height);

        // Calculate the horizontal and vertical delta vectors from pixel to pixel
        const pixel_delta_u = div(viewport_u, @floatFromInt(image_width));
        const pixel_delta_v = div(viewport_v, @floatFromInt(image_height));

        // Calculate the location of the upper left pixel
        const viewport_upper_left = sub(sub(sub(center, mul(w, focus_dist)), div(viewport_u, 2.0)), div(viewport_v, 2.0));

        const pixel00_loc = add(viewport_upper_left, mul(add(pixel_delta_u, pixel_delta_v), 0.5));

        // Calculate the camera defocus disk basis vectors
        const defocus_radius = focus_dist * @tan(degreesToRadians(defocus_angle / 2.0));
        const defocus_disk_u = mul(u, defocus_radius);
        const defocus_disk_v = mul(v, defocus_radius);

        return Camera{
            .image_width = image_width,
            .image_height = image_height,
            .center = center,
            .pixel00_loc = pixel00_loc,
            .pixel_delta_u = pixel_delta_u,
            .pixel_delta_v = pixel_delta_v,
            .defocus_disk_u = defocus_disk_u,
            .defocus_disk_v = defocus_disk_v,
            .defocus_angle = defocus_angle,
        };
    }

    pub fn getRay(self: Camera, i: u32, j: u32, rng: std.Random) Ray {
        const offset_u = randomFloat(rng) - 0.5;
        const offset_v = randomFloat(rng) - 0.5;

        const pixel_sample = add(add(self.pixel00_loc, mul(self.pixel_delta_u, @as(f64, @floatFromInt(i)) + offset_u)), mul(self.pixel_delta_v, @as(f64, @floatFromInt(j)) + offset_v));

        const ray_origin = if (self.defocus_angle <= 0) self.center else self.defocusDiskSample(rng);
        const ray_direction = sub(pixel_sample, ray_origin);
        return Ray.init(ray_origin, ray_direction);
    }

    fn defocusDiskSample(self: Camera, rng: std.Random) Point3 {
        const p = randomInUnitDisk(rng);
        return add(add(self.center, mul(self.defocus_disk_u, p[0])), mul(self.defocus_disk_v, p[1]));
    }
};

// ============================================================================
// Scenes
// ============================================================================

/// A camera without the pixel grid attached. Scenes describe where to stand and
/// what to look at; the resolution comes from the build options, so the two are
/// kept apart until the render actually starts.
const CameraSpec = struct {
    lookfrom: Point3,
    lookat: Point3,
    vup: Vec3 = Vec3{ 0, 1, 0 },
    /// Vertical field of view in degrees.
    vfov: f64,
    aspect_ratio: f64 = 16.0 / 9.0,
    defocus_angle: f64 = 0.0,
    focus_dist: f64 = 10.0,

    pub fn toCamera(self: CameraSpec, image_width: u32) Camera {
        return Camera.init(
            self.lookfrom,
            self.lookat,
            self.vup,
            self.vfov,
            self.aspect_ratio,
            image_width,
            self.defocus_angle,
            self.focus_dist,
        );
    }
};

/// Everything a render needs from a scene, and everything it has to free
/// afterwards. Meshes are copied into `primitives` and released by the builder,
/// so a 250k-triangle model is not held twice for the whole render.
const SceneData = struct {
    allocator: std.mem.Allocator,
    primitives: std.ArrayList(Primitive),
    lights: std.ArrayList(Light),
    camera: CameraSpec,
    background: Background,
    photons: PhotonBudget,

    pub fn init(allocator: std.mem.Allocator, camera: CameraSpec) SceneData {
        return SceneData{
            .allocator = allocator,
            .primitives = .empty,
            .lights = .empty,
            .camera = camera,
            .background = .sky,
            .photons = .{},
        };
    }

    pub fn deinit(self: *SceneData) void {
        self.primitives.deinit(self.allocator);
        self.lights.deinit(self.allocator);
    }

    pub fn addSphere(self: *SceneData, sphere: Sphere) !void {
        try self.primitives.append(self.allocator, Primitive{ .sphere = sphere });
    }

    /// A rectangle as two triangles, spanning `corner + s*edge_u + t*edge_v`
    /// for s, t in [0, 1].
    pub fn addQuad(self: *SceneData, corner: Point3, edge_u: Vec3, edge_v: Vec3, material: Material) !void {
        const a = corner;
        const b = add(corner, edge_u);
        const c = add(add(corner, edge_u), edge_v);
        const d = add(corner, edge_v);

        try self.primitives.append(self.allocator, Primitive{ .triangle = Triangle.init(a, b, c, material) });
        try self.primitives.append(self.allocator, Primitive{ .triangle = Triangle.init(a, c, d, material) });
    }

    pub fn addLight(self: *SceneData, light: Light) !void {
        try self.lights.append(self.allocator, light);
    }

    /// Copy a mesh's triangles into the scene. The mesh itself stays owned by
    /// the caller, which is free to release it as soon as this returns.
    pub fn addMesh(self: *SceneData, mesh: Mesh) !void {
        try self.primitives.ensureUnusedCapacity(self.allocator, mesh.triangles.len);
        for (mesh.triangles) |tri| {
            self.primitives.appendAssumeCapacity(Primitive{ .triangle = tri });
        }
    }
};

const SceneBuildFn = *const fn (allocator: std.mem.Allocator, io: std.Io) anyerror!SceneData;

const Scene = struct {
    name: []const u8,
    description: []const u8,
    build: SceneBuildFn,
    /// Fetched meshes used by this registered scene. No default is intentional:
    /// every registry entry must explicitly declare whether it fetches models,
    /// so adding a scene cannot silently evade manifest coverage.
    fetched_model_paths: []const []const u8,
};

/// Rendered when `--scene` is not given. Must only use models committed to the
/// repository, because CI renders it without running `make models`.
const default_scene_name = "cover";

/// Fetched by `make models`, not committed. See models/manifest.tsv.
const dragon_model_path = "models/xyzrgb_dragon.obj";
const bunny_model_path = "models/stanford-bunny.obj";
const spot_model_path = "models/spot.obj";

/// Load a model that `make models` fetches rather than one the repository
/// carries. A missing file here is the expected first run, not a broken
/// install, so it says what to do about it instead of reporting FileNotFound
/// and leaving the reader to work out which file and why.
fn loadFetchedMesh(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    material: Material,
) !Mesh {
    return Mesh.fromOBJ(allocator, io, path, material) catch |err| switch (err) {
        error.FileNotFound => {
            std.debug.print(
                "Error: {s} is not here. It is fetched rather than committed: run 'make models'.\n",
                .{path},
            );
            return err;
        },
        else => return err,
    };
}

const scenes = [_]Scene{
    .{
        .name = "cover",
        .description = "Ray Tracing in One Weekend cover: random spheres, a diamond teapot and a cube",
        .build = buildCoverScene,
        .fetched_model_paths = &.{},
    },
    .{
        .name = "cornell-box",
        .description = "Closed Cornell box lit by a ceiling panel, with a glass and a metal sphere",
        .build = buildCornellBoxScene,
        .fetched_model_paths = &.{},
    },
    .{
        .name = "glass-dragon",
        .description = "XYZ RGB Asian Dragon in glass, 250k triangles (needs 'make models')",
        .build = buildGlassDragonScene,
        .fetched_model_paths = &.{dragon_model_path},
    },
    .{
        .name = "glass-bunny",
        .description = "Stanford bunny in glass, 69k triangles: the quick caustic scene (needs 'make models')",
        .build = buildGlassBunnyScene,
        .fetched_model_paths = &.{bunny_model_path},
    },
    .{
        .name = "spot",
        .description = "Spot the cow under a daylit sky, with a glass sphere for company (needs 'make models')",
        .build = buildSpotScene,
        .fetched_model_paths = &.{spot_model_path},
    },
};

fn findScene(name: []const u8) ?*const Scene {
    for (&scenes) |*scene| {
        if (std.mem.eql(u8, scene.name, name)) return scene;
    }
    return null;
}

fn buildCoverScene(allocator: std.mem.Allocator, io: std.Io) !SceneData {
    var scene = SceneData.init(allocator, CameraSpec{
        .lookfrom = Point3{ 13, 2, 3 },
        .lookat = Point3{ 0, 0, 0 },
        .vfov = 20.0,
        .defocus_angle = 0.6,
        .focus_dist = 10.0,
    });
    errdefer scene.deinit();

    try scene.primitives.ensureTotalCapacity(allocator, 500);

    // Random number generator for scene generation
    var scene_prng = std.Random.DefaultPrng.init(0);
    const scene_rng = scene_prng.random();

    // Ground
    try scene.addSphere(Sphere.init(
        Point3{ 0, -1000, 0 },
        1000,
        Material.lambertian(Color{ 0.5, 0.5, 0.5 }),
    ));

    // Load test cube mesh
    {
        const cube_mesh = try Mesh.fromOBJ(
            allocator,
            io,
            "models/test_cube.obj",
            Material.lambertian(Color{ 0.8, 0.3, 0.3 }), // Red-ish
        );
        defer cube_mesh.deinit();

        try scene.addMesh(cube_mesh);
    }

    // Load teapot mesh
    {
        var teapot_mesh = try Mesh.fromOBJ(
            allocator,
            io,
            "models/teapot.obj",
            Material.dielectric(2.4), // Diamond (refractive index 2.4)
        );
        defer teapot_mesh.deinit();

        // Generate smooth normals for better shading
        try teapot_mesh.generateSmoothNormals(allocator);

        // Transform teapot: rotate, scale, and position
        // Rotate 30° around Y-axis, then scale and translate
        teapot_mesh.rotateY(30.0);
        teapot_mesh.scale(0.4);
        teapot_mesh.translate(Vec3{ 2.3, 1.0, 2.95 });

        try scene.addMesh(teapot_mesh);
    }

    // Random small spheres
    var a: i32 = -11;
    while (a < 11) : (a += 1) {
        var b: i32 = -11;
        while (b < 11) : (b += 1) {
            const choose_mat = randomFloat(scene_rng);
            const center = Point3{
                @as(f64, @floatFromInt(a)) + 0.9 * randomFloat(scene_rng),
                0.2,
                @as(f64, @floatFromInt(b)) + 0.9 * randomFloat(scene_rng),
            };

            if (length(sub(center, Point3{ 4, 0.2, 0 })) > 0.9) {
                if (choose_mat < 0.8) {
                    // Diffuse
                    const albedo = Color{
                        randomFloat(scene_rng) * randomFloat(scene_rng),
                        randomFloat(scene_rng) * randomFloat(scene_rng),
                        randomFloat(scene_rng) * randomFloat(scene_rng),
                    };
                    try scene.addSphere(Sphere.init(center, 0.2, Material.lambertian(albedo)));
                } else if (choose_mat < 0.95) {
                    // Metal
                    const albedo = Color{
                        randomFloatRange(scene_rng, 0.5, 1.0),
                        randomFloatRange(scene_rng, 0.5, 1.0),
                        randomFloatRange(scene_rng, 0.5, 1.0),
                    };
                    const fuzz = randomFloatRange(scene_rng, 0.0, 0.5);
                    try scene.addSphere(Sphere.init(center, 0.2, Material.metal(albedo, fuzz)));
                } else {
                    // Glass
                    try scene.addSphere(Sphere.init(center, 0.2, Material.dielectric(1.5)));
                }
            }
        }
    }

    // Three large spheres
    try scene.addSphere(Sphere.init(Point3{ 0, 1, 0 }, 1.0, Material.dielectric(1.5)));
    try scene.addSphere(Sphere.init(Point3{ -4, 1, 0 }, 1.0, Material.lambertian(Color{ 0.4, 0.2, 0.1 })));
    try scene.addSphere(Sphere.init(Point3{ 4, 1, 0 }, 1.0, Material.metal(Color{ 0.7, 0.6, 0.5 }, 0.0)));

    // Light source for caustics
    try scene.addLight(Light.pointLight(
        Point3{ 5, 10, 5 }, // Position above and to the side
        Color{ 1.0, 1.0, 1.0 }, // White light
        1000.0, // Power
    ));

    return scene;
}

/// The Cornell box, closed on five sides and lit only by the panel on its
/// ceiling. This is the scene the caustic map was built for: an open, sky-lit
/// field washes a caustic out, while a sealed room has nothing else to look at.
///
/// Dimensions follow the original measurements scaled to a 5.55-unit cube, and
/// the sixth wall is left off for the camera to look through. The background is
/// black, because a "closed" box that lets the sky in through that opening is
/// not closed at all.
fn buildCornellBoxScene(allocator: std.mem.Allocator, io: std.Io) !SceneData {
    _ = io;

    const size = 5.55;

    var scene = SceneData.init(allocator, CameraSpec{
        .lookfrom = Point3{ size / 2.0, size / 2.0, -8.0 },
        .lookat = Point3{ size / 2.0, size / 2.0, size / 2.0 },
        .vfov = 38.0,
        // The box is square, so anything wider just frames it in black.
        .aspect_ratio = 1.0,
    });
    errdefer scene.deinit();

    scene.background = .{ .solid = Color{ 0, 0, 0 } };
    // A closed room turns ~41% of emitted photons into stored caustic photons,
    // against ~7% for the open cover scene, so the map needs the extra room.
    scene.photons = .{ .emitted = 1_000_000, .capacity = 500_000 };

    const white = Material.lambertian(Color{ 0.73, 0.73, 0.73 });
    const red = Material.lambertian(Color{ 0.65, 0.05, 0.05 });
    const green = Material.lambertian(Color{ 0.12, 0.45, 0.15 });

    const x = Vec3{ size, 0, 0 };
    const y = Vec3{ 0, size, 0 };
    const z = Vec3{ 0, 0, size };

    try scene.addQuad(Point3{ 0, 0, 0 }, x, z, white); // floor
    try scene.addQuad(Point3{ 0, 0, size }, x, y, white); // back wall

    // The camera looks along +z, which puts +x on the left of the image, so
    // green goes on the x = 0 wall to land red on the left as in the original.
    try scene.addQuad(Point3{ 0, 0, 0 }, y, z, green);
    try scene.addQuad(Point3{ size, 0, 0 }, y, z, red);

    // The panel is set into the ceiling rather than hung below it. Hanging it
    // leaves a sliver of ceiling a few centimetres away that samples the light
    // across almost no distance, and direct lighting divides by the square of
    // that distance. Set into the opening the two are coplanar, every direction
    // from the ceiling to the panel is edge-on, and the term vanishes instead
    // of exploding.
    const panel_x0 = 1.925;
    const panel_z0 = 1.925;
    const panel_side = 1.7;
    const panel_x1 = panel_x0 + panel_side;
    const panel_z1 = panel_z0 + panel_side;

    // Ceiling, as four strips around the opening.
    try scene.addQuad(Point3{ 0, size, 0 }, x, Vec3{ 0, 0, panel_z0 }, white);
    try scene.addQuad(Point3{ 0, size, panel_z1 }, x, Vec3{ 0, 0, size - panel_z1 }, white);
    try scene.addQuad(Point3{ 0, size, panel_z0 }, Vec3{ panel_x0, 0, 0 }, Vec3{ 0, 0, panel_side }, white);
    try scene.addQuad(Point3{ panel_x1, size, panel_z0 }, Vec3{ size - panel_x1, 0, 0 }, Vec3{ 0, 0, panel_side }, white);

    const emission = Color{ 15.0, 15.0, 15.0 };
    const panel_corner = Point3{ panel_x0, size, panel_z0 };
    const panel_u = Vec3{ panel_side, 0, 0 };
    const panel_v = Vec3{ 0, 0, panel_side };

    // Same corner and edges for both, so the lamp faces the way the light says
    // it does: edge_u x edge_v points down into the room.
    try scene.addQuad(panel_corner, panel_u, panel_v, Material.diffuseLight(Color{ 1, 1, 1 }, 15.0));
    try scene.addLight(Light.quadLight(panel_corner, panel_u, panel_v, emission));

    // Glass focuses the panel into a caustic on the floor; the metal sphere is
    // there to bounce it around the room.
    try scene.addSphere(Sphere.init(Point3{ 1.85, 1.0, 2.6 }, 1.0, Material.dielectric(1.5)));
    try scene.addSphere(Sphere.init(Point3{ 3.9, 0.8, 3.7 }, 0.8, Material.metal(Color{ 0.8, 0.85, 0.88 }, 0.0)));

    return scene;
}

/// How a studio scene is set up around whichever model it is given.
const StudioOptions = struct {
    /// Degrees around Y before fitting, to turn the model towards the camera.
    rotate_y: f64 = 0.0,
    /// Longest side after fitting, in world units.
    size: f64 = 6.0,
    /// Half-width of the floor.
    floor: f64 = 14.0,
    floor_color: Color = Color{ 0.58, 0.56, 0.52 },
    /// Radiance of the panel overhead.
    ///
    /// This and `panel_scale` together decide how noisy a glass model looks,
    /// and they are worth understanding before either is changed. The floor
    /// finds this lamp by sampling it directly, so the floor is smooth however
    /// bright it is. Glass cannot: a path through it can only stumble onto the
    /// lamp by chance, and when it does it brings back the full radiance below.
    /// A small, fierce lamp therefore leaves the floor clean and the glass
    /// speckled, from the same light.
    ///
    /// Widening the panel and dimming it by the square keeps the total power,
    /// the exposure and the caustic's position identical while cutting that
    /// variance. Measured on `glass-dragon` at 600x338, 512 samples, over the
    /// dragon's flank:
    ///
    ///   panel_scale  emission   noise   relative deviation
    ///   0.55         26.0       25.7    5.88   (studio default: hard light)
    ///   0.85         10.9       21.4    --
    ///   1.10          6.5       19.5    2.86   (glass-dragon: soft light)
    ///
    /// The studio helper keeps the hard-light defaults because crisp shadows
    /// suit the smaller bunny. The 250k-triangle dragon opts into the soft
    /// setup below; its extra specular paths amplify the variance more than
    /// they benefit from the sharper shadow.
    emission: Color = Color{ 26.0, 25.0, 24.0 },
    /// Width of the panel as a fraction of the model's longest side.
    panel_scale: f64 = 0.55,
    photons: PhotonBudget = .{},
};

/// The resolved geometry and light values for a studio panel.
/// buildStudioScene is the only constructor; tests and future callers can
/// therefore inspect the exact area, radiance, and flux represented at once.
const StudioPanelSpec = struct {
    corner: Point3,
    u: Vec3,
    v: Vec3,
    radiance: Color,
    intensity: f64,

    fn area(self: StudioPanelSpec) f64 {
        return length(cross(self.u, self.v));
    }

    fn material(self: StudioPanelSpec) Material {
        const hue = if (self.intensity > 0.0) div(self.radiance, self.intensity) else Color{ 1, 1, 1 };
        return Material.diffuseLight(hue, self.intensity);
    }

    fn light(self: StudioPanelSpec) Light {
        return Light.quadLight(self.corner, self.u, self.v, self.radiance);
    }
};

fn makeStudioPanelSpec(model_box: AABB, center: Point3, reach: f64, options: StudioOptions) StudioPanelSpec {
    const panel_side = reach * options.panel_scale;
    const panel_corner = Point3{
        center[0] - panel_side / 2.0,
        model_box.y.max + reach * 0.9,
        center[2] - panel_side / 2.0,
    };

    const brightest = @max(@max(options.emission[0], options.emission[1]), options.emission[2]);
    return .{
        .corner = panel_corner,
        .u = Vec3{ panel_side, 0, 0 },
        .v = Vec3{ 0, 0, panel_side },
        .radiance = options.emission,
        .intensity = brightest,
    };
}

/// One model on a floor under a panel, against a near-black sky.
///
/// Lit this way rather than by daylight because an open, sky-lit field washes
/// a caustic out, which is the whole reason these scenes exist. The camera and
/// the lamp are placed from the model's own fitted bounds, so pointing this at
/// a different model needs no new constants: that is what makes it worth
/// sharing between the dragon and the bunny.
fn buildStudioScene(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_path: []const u8,
    material: Material,
    options: StudioOptions,
) !SceneData {
    var scene = SceneData.init(allocator, CameraSpec{
        // Replaced below, once the model's fitted size is known.
        .lookfrom = Point3{ 0, 3, 11 },
        .lookat = Point3{ 0, 1, 0 },
        .vfov = 32.0,
    });
    errdefer scene.deinit();

    scene.background = .{ .solid = Color{ 0.02, 0.025, 0.035 } };
    scene.photons = options.photons;

    // A flat floor rather than a sphere of radius 1000: the photon grid is
    // sized from the scene, and a floor that is honestly flat keeps that box
    // tight around the part of the world the caustic lands on.
    try scene.addQuad(
        Point3{ -options.floor, 0, -options.floor },
        Vec3{ 2 * options.floor, 0, 0 },
        Vec3{ 0, 0, 2 * options.floor },
        Material.lambertian(options.floor_color),
    );

    var model_box: AABB = undefined;
    {
        var model = try loadFetchedMesh(allocator, io, model_path, material);
        defer model.deinit();

        try model.generateSmoothNormals(allocator);
        model.rotateY(options.rotate_y);
        model.fitTo(Point3{ 0, 0, 0 }, options.size);
        model.placeOnGround(0.0);

        model_box = model.bounds();
        try scene.addMesh(model);
    }

    const center = Point3{
        (model_box.x.min + model_box.x.max) / 2.0,
        (model_box.y.min + model_box.y.max) / 2.0,
        (model_box.z.min + model_box.z.max) / 2.0,
    };
    const reach = @max(@max(model_box.x.size(), model_box.y.size()), model_box.z.size());

    // Frame whatever the model turned out to be rather than a hand-tuned guess.
    const distance = reach * 1.9;
    scene.camera = CameraSpec{
        .lookfrom = Point3{ center[0] - 0.35 * reach, center[1] + 0.55 * reach, center[2] + distance },
        .lookat = center,
        .vfov = 34.0,
        .defocus_angle = 0.25,
        .focus_dist = distance,
    };

    // A panel over the model, high enough to light the floor around it.
    const panel = makeStudioPanelSpec(model_box, center, reach, options);
    try scene.addQuad(panel.corner, panel.u, panel.v, panel.material());
    try scene.addLight(panel.light());

    return scene;
}

/// The glass dragon: the XYZ RGB Asian Dragon rendered as a dielectric, which
/// is the classic photon-mapping subject and the reason these scenes exist.
///
/// The model is fetched rather than committed, so it may not be there.
fn buildGlassDragonScene(allocator: std.mem.Allocator, io: std.Io) !SceneData {
    return buildStudioScene(allocator, io, dragon_model_path, Material.dielectric(1.5), .{
        .rotate_y = 140.0,
        .size = 6.0,
        // The dragon takes a lot of low-probability paths through thick glass.
        // A twice-as-wide panel at one quarter radiance keeps light power and
        // exposure unchanged while making those paths four times more likely
        // to find the emitter.
        .panel_scale = 1.10,
        .emission = Color{ 6.5, 6.25, 6.0 },
        // Glass over a large floor sends a lot of photons a long way, and a
        // closed budget would stop the emission early and dim the caustic.
        .photons = .{ .emitted = 2_000_000, .capacity = 700_000 },
    });
}

/// The Stanford bunny in glass. The same studio as the dragon, at 69,451
/// triangles instead of 249,882, which makes it the one to iterate on when
/// changing anything about caustics: it builds its BVH in a fraction of the
/// time and still throws a proper caustic.
fn buildGlassBunnyScene(allocator: std.mem.Allocator, io: std.Io) !SceneData {
    return buildStudioScene(allocator, io, bunny_model_path, Material.dielectric(1.5), .{
        // The bunny faces the camera-left as it comes; turn it to a three-quarter view.
        .rotate_y = 270.0,
        .size = 4.5,
        // A third of the emitted photons come back as caustic photons here,
        // against a tenth for the dragon: less glass to get lost inside.
        .photons = .{ .emitted = 2_000_000, .capacity = 700_000 },
    });
}

/// Spot, Keenan Crane's cow, lit by daylight rather than staged in the dark.
///
/// Deliberately the plain one: a lambertian mesh under the sky, with no
/// dielectric anywhere. It is also the only model here whose faces carry
/// texture indices (`f v/vt`), so it exercises a corner of the OBJ parser the
/// other models never reach.
fn buildSpotScene(allocator: std.mem.Allocator, io: std.Io) !SceneData {
    var scene = SceneData.init(allocator, CameraSpec{
        .lookfrom = Point3{ 0, 3, 11 },
        .lookat = Point3{ 0, 1, 0 },
        .vfov = 32.0,
    });
    errdefer scene.deinit();

    // One small glass sphere converts about a third of the emitted photons
    // into stored caustic photons, which the default capacity cannot hold.
    scene.photons = .{ .emitted = 1_000_000, .capacity = 400_000 };

    const floor = 30.0;
    try scene.addQuad(
        Point3{ -floor, 0, -floor },
        Vec3{ 2 * floor, 0, 0 },
        Vec3{ 0, 0, 2 * floor },
        Material.lambertian(Color{ 0.48, 0.52, 0.42 }),
    );

    var spot_box: AABB = undefined;
    {
        var spot = try loadFetchedMesh(
            allocator,
            io,
            spot_model_path,
            Material.lambertian(Color{ 0.76, 0.34, 0.30 }),
        );
        defer spot.deinit();

        try spot.generateSmoothNormals(allocator);
        spot.rotateY(215.0);
        spot.fitTo(Point3{ 0, 0, 0 }, 4.0);
        spot.placeOnGround(0.0);

        spot_box = spot.bounds();
        try scene.addMesh(spot);
    }

    const center = Point3{
        (spot_box.x.min + spot_box.x.max) / 2.0,
        (spot_box.y.min + spot_box.y.max) / 2.0,
        (spot_box.z.min + spot_box.z.max) / 2.0,
    };
    const reach = @max(@max(spot_box.x.size(), spot_box.y.size()), spot_box.z.size());
    const distance = reach * 2.1;

    scene.camera = CameraSpec{
        .lookfrom = Point3{ center[0] + 0.5 * reach, center[1] + 0.45 * reach, center[2] + distance },
        .lookat = center,
        .vfov = 34.0,
        .focus_dist = distance,
    };

    // A glass sphere beside her, so the scene still has a caustic to show and
    // the photon grid still has something to anchor on.
    try scene.addSphere(Sphere.init(
        Point3{ center[0] - reach * 0.42, reach * 0.26, center[2] + reach * 0.55 },
        reach * 0.26,
        Material.dielectric(1.5),
    ));

    try scene.addLight(Light.pointLight(
        Point3{ 5, 9, 4 },
        Color{ 1.0, 1.0, 1.0 },
        900.0,
    ));

    return scene;
}

// ============================================================================
// Timing
// ============================================================================

/// Stopwatch over the render's stages. Loading a 250k-triangle model, building
/// a BVH over it and shooting photons at it are three very different costs, and
/// one total tells you nothing about which of them to worry about.
const StageTimer = struct {
    io: std.Io,
    last: std.Io.Timestamp,

    pub fn start(io: std.Io) StageTimer {
        return StageTimer{ .io = io, .last = std.Io.Timestamp.now(io, .awake) };
    }

    pub fn lap(self: *StageTimer) std.Io.Duration {
        const now = std.Io.Timestamp.now(self.io, .awake);
        const elapsed = self.last.durationTo(now);
        self.last = now;
        return elapsed;
    }
};

// ============================================================================
// Command Line
// ============================================================================

const ProbeFormat = enum {
    human,
    json,
};

const CliArgs = struct {
    scene: *const Scene,
    debug_view: DebugView = .off,
    /// Pixel to follow paths through instead of rendering, from `--probe=x,y`.
    probe: ?[2]u32 = null,
    adaptive: AdaptiveSampling,
    probe_format: ProbeFormat = .human,
    ray_packets: bool = false,
};

/// Returns null when the program has already said everything it was asked to
/// (`--help`, `--list-scenes`) and should exit successfully without rendering.
fn parseArgs(allocator: std.mem.Allocator, args: std.process.Args) !?CliArgs {
    var it = try args.iterateAllocator(allocator);
    defer it.deinit();
    _ = it.skip(); // program name

    var scene_name: []const u8 = default_scene_name;
    var debug_view: DebugView = .off;
    var probe: ?[2]u32 = null;
    var adaptive_enabled = false;
    var adaptive_minimum: u32 = @min(build_options.samples_per_pixel, @as(u32, 4));
    var adaptive_maximum: u32 = build_options.samples_per_pixel;
    var adaptive_threshold: f64 = 0.05;
    var probe_format: ProbeFormat = .human;
    var ray_packets = false;

    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            printUsage();
            return null;
        } else if (std.mem.eql(u8, arg, "--list-scenes")) {
            printScenes();
            return null;
        } else if (std.mem.eql(u8, arg, "--list-debug-views")) {
            printDebugViews();
            return null;
        } else if (std.mem.startsWith(u8, arg, "--scene=")) {
            scene_name = arg["--scene=".len..];
        } else if (std.mem.eql(u8, arg, "--scene")) {
            scene_name = it.next() orelse {
                std.debug.print("Error: --scene needs a scene name\n\n", .{});
                printScenes();
                return error.MissingSceneName;
            };
        } else if (std.mem.startsWith(u8, arg, "--debug=") or std.mem.eql(u8, arg, "--debug")) {
            const value = if (std.mem.startsWith(u8, arg, "--debug="))
                arg["--debug=".len..]
            else
                it.next() orelse {
                    std.debug.print("Error: --debug needs a view name\n\n", .{});
                    printDebugViews();
                    return error.MissingDebugView;
                };
            debug_view = DebugView.parse(value) orelse {
                std.debug.print("Error: unknown debug view '{s}'\n\n", .{value});
                printDebugViews();
                return error.UnknownDebugView;
            };
        } else if (std.mem.eql(u8, arg, "--ray-packets")) {
            ray_packets = true;
        } else if (std.mem.eql(u8, arg, "--adaptive")) {
            adaptive_enabled = true;
        } else if (std.mem.startsWith(u8, arg, "--adaptive-min=")) {
            adaptive_minimum = std.fmt.parseInt(u32, arg["--adaptive-min=".len..], 10) catch {
                std.debug.print("Error: --adaptive-min must be an integer\n", .{});
                return error.InvalidAdaptive;
            };
        } else if (std.mem.eql(u8, arg, "--adaptive-min")) {
            const value = it.next() orelse {
                std.debug.print("Error: --adaptive-min needs a sample count\n", .{});
                return error.MissingAdaptiveMinimum;
            };
            adaptive_minimum = std.fmt.parseInt(u32, value, 10) catch {
                std.debug.print("Error: --adaptive-min must be an integer\n", .{});
                return error.InvalidAdaptive;
            };
        } else if (std.mem.startsWith(u8, arg, "--adaptive-max=")) {
            adaptive_maximum = std.fmt.parseInt(u32, arg["--adaptive-max=".len..], 10) catch {
                std.debug.print("Error: --adaptive-max must be an integer\n", .{});
                return error.InvalidAdaptive;
            };
        } else if (std.mem.eql(u8, arg, "--adaptive-max")) {
            const value = it.next() orelse {
                std.debug.print("Error: --adaptive-max needs a sample count\n", .{});
                return error.MissingAdaptiveMaximum;
            };
            adaptive_maximum = std.fmt.parseInt(u32, value, 10) catch {
                std.debug.print("Error: --adaptive-max must be an integer\n", .{});
                return error.InvalidAdaptive;
            };
        } else if (std.mem.startsWith(u8, arg, "--adaptive-threshold=")) {
            adaptive_threshold = std.fmt.parseFloat(f64, arg["--adaptive-threshold=".len..]) catch {
                std.debug.print("Error: --adaptive-threshold must be a number\n", .{});
                return error.InvalidAdaptive;
            };
        } else if (std.mem.eql(u8, arg, "--adaptive-threshold")) {
            const value = it.next() orelse {
                std.debug.print("Error: --adaptive-threshold needs a threshold\n", .{});
                return error.MissingAdaptiveThreshold;
            };
            adaptive_threshold = std.fmt.parseFloat(f64, value) catch {
                std.debug.print("Error: --adaptive-threshold must be a number\n", .{});
                return error.InvalidAdaptive;
            };
        } else if (std.mem.startsWith(u8, arg, "--probe-format=") or std.mem.eql(u8, arg, "--probe-format")) {
            const value = if (std.mem.startsWith(u8, arg, "--probe-format="))
                arg["--probe-format=".len..]
            else
                it.next() orelse {
                    std.debug.print("Error: --probe-format needs human or json\n", .{});
                    return error.MissingProbeFormat;
                };
            probe_format = if (std.mem.eql(u8, value, "human"))
                .human
            else if (std.mem.eql(u8, value, "json"))
                .json
            else {
                std.debug.print("Error: unknown probe format '{s}' (expected human or json)\n", .{value});
                return error.UnknownProbeFormat;
            };
        } else if (std.mem.startsWith(u8, arg, "--probe=")) {
            const value = arg["--probe=".len..];
            const comma = std.mem.indexOfScalar(u8, value, ',') orelse {
                std.debug.print("Error: --probe needs x,y\n", .{});
                return error.InvalidProbe;
            };
            probe = .{
                std.fmt.parseInt(u32, value[0..comma], 10) catch {
                    std.debug.print("Error: --probe x must be a number\n", .{});
                    return error.InvalidProbe;
                },
                std.fmt.parseInt(u32, value[comma + 1 ..], 10) catch {
                    std.debug.print("Error: --probe y must be a number\n", .{});
                    return error.InvalidProbe;
                },
            };
        } else {
            std.debug.print("Error: unknown argument '{s}'\n\n", .{arg});
            printUsage();
            return error.UnknownArgument;
        }
    }

    // The scene name borrows the iterator's buffer, but the scene it resolves
    // to is a static entry in `scenes`, so nothing outlives `it`.
    const scene = findScene(scene_name) orelse {
        std.debug.print("Error: unknown scene '{s}'\n\n", .{scene_name});
        printScenes();
        return error.UnknownScene;
    };

    const adaptive = AdaptiveSampling{
        .enabled = adaptive_enabled,
        .minimum = adaptive_minimum,
        .maximum = adaptive_maximum,
        .threshold = adaptive_threshold,
    };
    if (adaptive.enabled) {
        if (adaptive.validationError(build_options.samples_per_pixel)) |validation_error| {
            switch (validation_error) {
                .zero_minimum => std.debug.print("Error: --adaptive-min must be at least 1\n", .{}),
                .minimum_above_fixed_budget => std.debug.print("Error: --adaptive-min ({d}) exceeds fixed -Dsamples budget ({d}); adaptive bounds must not exceed -Dsamples\n", .{ adaptive.minimum, build_options.samples_per_pixel }),
                .maximum_above_fixed_budget => std.debug.print("Error: --adaptive-max ({d}) exceeds fixed -Dsamples budget ({d}); adaptive bounds must not exceed -Dsamples\n", .{ adaptive.maximum, build_options.samples_per_pixel }),
                .maximum_below_minimum => std.debug.print("Error: adaptive bounds require 1 <= --adaptive-min <= --adaptive-max\n", .{}),
                .negative_threshold => std.debug.print("Error: --adaptive-threshold must be greater than or equal to 0\n", .{}),
                .non_finite_threshold => std.debug.print("Error: --adaptive-threshold must be finite (not NaN or infinite)\n", .{}),
            }
            return error.InvalidAdaptive;
        }
    }

    return CliArgs{ .scene = scene, .debug_view = debug_view, .probe = probe, .adaptive = adaptive, .probe_format = probe_format, .ray_packets = ray_packets };
}

fn printUsage() void {
    std.debug.print(
        \\Usage: zaytracer [options]
        \\
        \\Renders a scene to image.ppm.
        \\
        \\Options:
        \\  --scene=<name>       Scene to render (default: {s})
        \\  --list-scenes        List the available scenes and exit
        \\  --debug=<view>       Render a diagnostic view instead of the image
        \\  --list-debug-views   List the available diagnostic views and exit
        \\  --probe=<x>,<y>      Print the paths through one pixel and exit
        \\  --adaptive           Enable variance-aware per-pixel sampling
        \\  --adaptive-min=<n>   Minimum adaptive samples per pixel (default: min(4, -Dsamples))
        \\  --adaptive-max=<n>   Maximum adaptive samples per pixel (default: -Dsamples)
        \\  --adaptive-threshold=<x>
        \\                       Relative luminance deviation to converge (default: 0.05)
        \\  --probe-format=<fmt> Probe format: human (default) or json
        \\  --ray-packets       Use 4-lane BVH ray packets for fixed ordinary renders
        \\  -h, --help           Show this help and exit
        \\
        \\Adaptive sampling is off by default. Its parameters do not alter fixed
        \\-Dsamples rendering unless --adaptive is present. Adaptive min/max are
        \\bounded by -Dsamples and values above that fixed budget are rejected.
        \\
        \\Image size, fixed sample count, multithreading and the std.Io backend are
        \\build options; see the README for -Dwidth, -Dsamples, -Dmultithreading
        \\and -Dio.
        \\
    , .{default_scene_name});
}

fn printDebugViews() void {
    std.debug.print(
        \\Available debug views (--debug=<view>):
        \\  off                Ordinary render (default)
        \\  normals            Shading normal of the first surface hit
        \\  geometric-normals  The triangle's own normal, for comparison
        \\  normal-flip        Red where the shading and geometric normals disagree
        \\  bounces            Path length, black through blue to red
        \\  termination        Red depth-exhausted, green roulette, blue escaped
        \\  material           Glass blue, metal yellow, matte grey, lights white
        \\  variance           Sample disagreement per pixel: where speckle is
        \\  firefly            Where one rare bright sample carries the pixel
        \\
    , .{});
}

fn printScenes() void {
    std.debug.print("Available scenes:\n", .{});
    for (&scenes) |scene| {
        const marker = if (std.mem.eql(u8, scene.name, default_scene_name)) " (default)" else "";
        std.debug.print("  {s}{s}\n      {s}\n", .{ scene.name, marker, scene.description });
    }
}

// ============================================================================
// Color Utilities
// ============================================================================

fn writeColor(file: std.Io.File, io: std.Io, rendered: RenderedPixel, gamma: bool) !void {
    const averaged = averageRenderedPixel(rendered);
    var r = averaged[0];
    var g = averaged[1];
    var b = averaged[2];

    // Apply gamma correction (gamma=2.0, so sqrt)
    if (gamma) {
        r = @sqrt(r);
        g = @sqrt(g);
        b = @sqrt(b);
    }

    // Convert to 0-255 range
    const ir = @as(u8, @intFromFloat(256.0 * std.math.clamp(r, 0.0, 0.999)));
    const ig = @as(u8, @intFromFloat(256.0 * std.math.clamp(g, 0.0, 0.999)));
    const ib = @as(u8, @intFromFloat(256.0 * std.math.clamp(b, 0.0, 0.999)));

    var buf: [64]u8 = undefined;
    const line = try std.fmt.bufPrint(&buf, "{d} {d} {d}\n", .{ ir, ig, ib });
    try file.writeStreamingAll(io, line);
}

// ============================================================================
// Multithreading Support
// ============================================================================

const Tile = struct {
    start_x: u32,
    start_y: u32,
    end_x: u32,
    end_y: u32,
};

const TileQueue = struct {
    tiles: []const Tile,
    current_index: std.atomic.Value(usize),

    pub fn init(tiles: []const Tile) TileQueue {
        return TileQueue{
            .tiles = tiles,
            .current_index = std.atomic.Value(usize).init(0),
        };
    }

    pub fn getNextTile(self: *TileQueue) ?Tile {
        const index = self.current_index.fetchAdd(1, .monotonic);
        if (index >= self.tiles.len) {
            return null;
        }
        return self.tiles[index];
    }
};

const PixelBuffer = struct {
    pixels: []RenderedPixel,
    width: u32,
    height: u32,

    pub fn init(allocator: std.mem.Allocator, width: u32, height: u32) !PixelBuffer {
        const pixels = try allocator.alloc(RenderedPixel, width * height);
        @memset(pixels, RenderedPixel{ .color = Color{ 0, 0, 0 }, .samples = 1 });
        return PixelBuffer{
            .pixels = pixels,
            .width = width,
            .height = height,
        };
    }

    pub fn deinit(self: PixelBuffer, allocator: std.mem.Allocator) void {
        allocator.free(self.pixels);
    }

    pub fn set(self: *PixelBuffer, x: u32, y: u32, rendered: RenderedPixel) void {
        self.pixels[y * self.width + x] = rendered;
    }

    pub fn get(self: PixelBuffer, x: u32, y: u32) RenderedPixel {
        return self.pixels[y * self.width + x];
    }
};

const Progress = struct {
    completed_tiles: std.atomic.Value(usize),
    total_tiles: usize,
    mutex: std.Io.Mutex,
    io: std.Io,

    pub fn init(io: std.Io, total_tiles: usize) Progress {
        return Progress{
            .completed_tiles = std.atomic.Value(usize).init(0),
            .total_tiles = total_tiles,
            .mutex = .init,
            .io = io,
        };
    }

    pub fn increment(self: *Progress, thread_id: u32) void {
        const completed = self.completed_tiles.fetchAdd(1, .monotonic) + 1;

        // Print progress every 10 tiles to reduce output spam
        if (completed % 10 == 0 or completed == self.total_tiles) {
            self.mutex.lockUncancelable(self.io);
            defer self.mutex.unlock(self.io);

            const percentage = @as(f64, @floatFromInt(completed)) / @as(f64, @floatFromInt(self.total_tiles)) * 100.0;
            std.debug.print("\rProgress: {d:.1}% ({d}/{d} tiles) - Thread {d}    ", .{ percentage, completed, self.total_tiles, thread_id });
        }
    }

    pub fn finish(self: *Progress) void {
        std.debug.print("\rRendering complete: 100.0% ({d}/{d} tiles)\n", .{ self.total_tiles, self.total_tiles });
    }
};

const WorkerContext = struct {
    queue: *TileQueue,
    pixel_buffer: *PixelBuffer,
    camera: *const Camera,
    render: RenderContext,
    samples_per_pixel: u32,
    thread_id: u32,
    progress: *Progress,
    debug_view: DebugView = .off,
    adaptive: AdaptiveSampling,
    ray_packets: bool,
};

fn generateTiles(allocator: std.mem.Allocator, width: u32, height: u32, tile_size: u32) ![]Tile {
    var tiles = try std.ArrayList(Tile).initCapacity(allocator, 100);

    var y: u32 = 0;
    while (y < height) {
        var x: u32 = 0;
        while (x < width) {
            try tiles.append(allocator, Tile{
                .start_x = x,
                .start_y = y,
                .end_x = @min(x + tile_size, width),
                .end_y = @min(y + tile_size, height),
            });
            x += tile_size;
        }
        y += tile_size;
    }

    return tiles.toOwnedSlice(allocator);
}

fn workerThread(ctx: *WorkerContext) void {
    // Each thread gets unique RNG seed
    var prng = std.Random.DefaultPrng.init(42 + @as(u64, ctx.thread_id) * 12345);
    const rng = prng.random();

    // Process tiles until queue is empty
    while (ctx.queue.getNextTile()) |tile| {
        // Render this tile
        var y = tile.start_y;
        while (y < tile.end_y) : (y += 1) {
            var x = tile.start_x;

            if (ctx.ray_packets and !ctx.adaptive.enabled and ctx.debug_view == .off) {
                while (x + 3 < tile.end_x) : (x += 4) {
                    const packet_colors = renderPixelPacket4Fixed(
                        ctx.render,
                        ctx.camera.*,
                        x,
                        y,
                        ctx.samples_per_pixel,
                        rng,
                    );
                    for (0..4) |lane| {
                        ctx.pixel_buffer.set(x + @as(u32, @intCast(lane)), y, packet_colors[lane]);
                    }
                }
            }

            while (x < tile.end_x) : (x += 1) {
                const pixel_color = renderPixel(
                    ctx.render,
                    ctx.camera.*,
                    x,
                    y,
                    ctx.samples_per_pixel,
                    rng,
                    ctx.debug_view,
                    ctx.adaptive,
                );

                // Write to shared buffer (no race condition - each thread writes different tiles)
                ctx.pixel_buffer.set(x, y, pixel_color);
            }
        }

        // Update progress
        ctx.progress.increment(ctx.thread_id);
    }
}

// ============================================================================
// Main
// ============================================================================

pub fn main(init: std.process.Init.Minimal) !void {
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const args = try parseArgs(allocator, init.args) orelse return;

    var io_backend: IoBackend = undefined;
    try io_backend.init(allocator);
    defer io_backend.deinit();
    const io = io_backend.io();

    std.debug.print("Scene: {s}\n", .{args.scene.name});
    var timer = StageTimer.start(io);
    var scene = try args.scene.build(allocator, io);
    defer scene.deinit();
    std.debug.print("Scene built in {f}\n", .{timer.lap()});

    // Build BVH for efficient ray-object intersection
    std.debug.print("Building BVH from {d} primitives...\n", .{scene.primitives.items.len});
    const world = try BVH.init(allocator, scene.primitives.items);
    defer world.deinit();
    std.debug.print("BVH built with {d} nodes in {f}\n", .{ world.nodes.len, timer.lap() });

    // Build photon map for caustics
    std.debug.print("Building photon map for caustics...\n", .{});
    const scene_box = if (world.nodes.len > 0) world.nodes[0].bbox else AABB.empty;
    const photon_bounds = derivePhotonBounds(scene.primitives.items, scene_box);
    const cell = photon_bounds.cellSize(photon_grid_size);
    std.debug.print(
        "Photon grid covers ({d:.2}, {d:.2}, {d:.2})..({d:.2}, {d:.2}, {d:.2}), cells of {d:.3} x {d:.3} x {d:.3}\n",
        .{
            photon_bounds.min[0], photon_bounds.min[1], photon_bounds.min[2],
            photon_bounds.max[0], photon_bounds.max[1], photon_bounds.max[2],
            cell[0],              cell[1],              cell[2],
        },
    );
    var photon_map = try PhotonMap.init(
        allocator,
        scene.photons.capacity,
        photon_bounds.min,
        photon_bounds.max,
        photon_grid_size,
    );
    defer photon_map.deinit();

    // Emit photons from light
    var photon_prng = std.Random.DefaultPrng.init(12345);
    const photon_rng = photon_prng.random();

    // Caustics are gathered from a single light: a scene with none simply
    // renders without them.
    if (scene.lights.items.len > 0) {
        const light = scene.lights.items[0];
        if (scene.lights.items.len > 1) {
            std.debug.print("Note: {d} lights in scene, emitting photons from the first only\n", .{scene.lights.items.len});
        }

        const projection = try ProjectionMap.init(allocator, light.position, world, photon_rng);
        defer projection.deinit();
        std.debug.print(
            "Projection map: {d} of {d} directions reach specular geometry ({d:.2}% of the sphere)\n",
            .{ projection.cells.len, ProjectionMap.cell_count, projection.sphereFraction() * 100.0 },
        );

        const photon_count = emitPhotonsFromLight(light, world, &photon_map, scene.photons.emitted, projection, photon_rng);
        std.debug.print("Emitted {d} photons, stored {d} caustic photons\n", .{ scene.photons.emitted, photon_count });
        if (photon_count >= scene.photons.capacity) {
            // Emission stops once the map is full, so the remaining photons never
            // get traced and the caustics are missing that share of the light.
            std.debug.print("Warning: photon map hit its capacity of {d}; the caustics are missing the light that was never emitted\n", .{scene.photons.capacity});
        }

        // Build spatial grid for fast photon queries
        try photon_map.buildGrid(photon_count);
        std.debug.print("Built photon spatial grid, caustic pass took {f}\n", .{timer.lap()});
    } else {
        std.debug.print("Scene has no lights: skipping caustics\n", .{});
    }

    // Camera setup - scene chooses the framing, build options the quality
    // Preview: -Dwidth=400 -Dsamples=10 (fast, ~5-10 seconds)
    // Final: -Dwidth=1200 -Dsamples=500 (slow, ~minutes to hours)
    const camera = scene.camera.toCamera(build_options.image_width);

    const max_depth: i32 = 50;

    const render_ctx = RenderContext{
        .world = world,
        .background = scene.background,
        .photon_map = &photon_map,
        .lights = scene.lights.items,
        .max_depth = max_depth,
    };

    const samples_per_pixel: u32 = build_options.samples_per_pixel; // Configurable via -Dsamples=N

    if (args.adaptive.enabled) {
        std.debug.print(
            "Adaptive sampling: {d}..{d} samples/pixel, threshold {d:.4}\n",
            .{ args.adaptive.minimum, args.adaptive.maximum, args.adaptive.threshold },
        );
    }
    if (args.ray_packets) {
        std.debug.print("Ray packets: 4-lane primary BVH traversal enabled\n", .{});
    }

    if (args.probe) |p| {
        // A probe answers a question about a handful of paths, so it prints and
        // stops rather than leaving a half-written image behind.
        var probe_prng = std.Random.DefaultPrng.init(42);
        try probeInBounds(camera, p[0], p[1]);
        try probePixel(allocator, io, render_ctx, camera, p[0], p[1], samples_per_pixel, args.probe_format, probe_prng.random());
        return;
    }

    // Configuration (build-time constants from build.zig)
    const use_multithreading = build_options.use_multithreading; // Set via -Dmultithreading=true/false
    const tile_size: u32 = 32; // 32x32 pixel tiles (only used if multithreading)

    // Create output file
    const file = try std.Io.Dir.cwd().createFile(io, "image.ppm", .{});
    defer file.close(io);

    // Write PPM header
    var header_buf: [256]u8 = undefined;
    const header = try std.fmt.bufPrint(&header_buf, "P3\n{d} {d}\n255\n", .{ camera.image_width, camera.image_height });
    try file.writeStreamingAll(io, header);

    if (comptime use_multithreading) {
        // ===== MULTI-THREADED PATH =====
        const num_threads = try std.Thread.getCpuCount();
        std.debug.print("Multi-threaded mode: Using {d} threads\n", .{num_threads});

        // Generate tiles
        const tiles = try generateTiles(allocator, camera.image_width, camera.image_height, tile_size);
        defer allocator.free(tiles);
        std.debug.print("Generated {d} tiles of size {d}x{d}\n", .{ tiles.len, tile_size, tile_size });

        // Create tile queue and progress tracker
        var tile_queue = TileQueue.init(tiles);
        var progress = Progress.init(io, tiles.len);

        // Create shared pixel buffer
        var pixel_buffer = try PixelBuffer.init(allocator, camera.image_width, camera.image_height);
        defer pixel_buffer.deinit(allocator);

        // Spawn worker threads
        var threads = try allocator.alloc(std.Thread, num_threads);
        defer allocator.free(threads);

        var contexts = try allocator.alloc(WorkerContext, num_threads);
        defer allocator.free(contexts);

        std.debug.print("Starting render...\n", .{});
        for (0..num_threads) |i| {
            contexts[i] = WorkerContext{
                .queue = &tile_queue,
                .pixel_buffer = &pixel_buffer,
                .camera = &camera,
                .render = render_ctx,
                .samples_per_pixel = samples_per_pixel,
                .thread_id = @intCast(i),
                .progress = &progress,
                .debug_view = args.debug_view,
                .adaptive = args.adaptive,
                .ray_packets = args.ray_packets,
            };

            threads[i] = try std.Thread.spawn(.{}, workerThread, .{&contexts[i]});
        }

        // Wait for all threads to finish
        for (threads) |thread| {
            thread.join();
        }

        progress.finish();
        std.debug.print("Writing to file...\n", .{});

        // Write all pixels from buffer
        var y: u32 = 0;
        while (y < camera.image_height) : (y += 1) {
            var x: u32 = 0;
            while (x < camera.image_width) : (x += 1) {
                const color = pixel_buffer.get(x, y);
                try writeColor(file, io, color, args.debug_view.wantsGamma());
            }
        }
    } else {
        // ===== SINGLE-THREADED PATH (original) =====
        std.debug.print("Single-threaded mode\n", .{});

        // Random number generator
        var prng = std.Random.DefaultPrng.init(42);
        const rng = prng.random();

        // Render
        var j: u32 = 0;
        while (j < camera.image_height) : (j += 1) {
            std.debug.print("\rScanlines remaining: {d} ", .{camera.image_height - j});

            var i: u32 = 0;

            if (args.ray_packets and !args.adaptive.enabled and args.debug_view == .off) {
                while (i + 3 < camera.image_width) : (i += 4) {
                    const packet_colors = renderPixelPacket4Fixed(render_ctx, camera, i, j, samples_per_pixel, rng);
                    for (0..4) |lane| {
                        try writeColor(file, io, packet_colors[lane], args.debug_view.wantsGamma());
                    }
                }
            }

            while (i < camera.image_width) : (i += 1) {
                const pixel_color = renderPixel(render_ctx, camera, i, j, samples_per_pixel, rng, args.debug_view, args.adaptive);
                try writeColor(file, io, pixel_color, args.debug_view.wantsGamma());
            }
        }
    }

    std.debug.print("\rRendered in {f}\n", .{timer.lap()});
}

// ============================================================================
// Tests - Caustic Photon Mapping
// ============================================================================

test "projection map samples stay inside the cell they belong to" {
    var prng = std.Random.DefaultPrng.init(7);
    const rng = prng.random();

    const theta_f = @as(f64, ProjectionMap.theta_cells);
    const phi_f = @as(f64, ProjectionMap.phi_cells);

    for (0..ProjectionMap.cell_count) |cell| {
        const dir = ProjectionMap.sampleCell(cell, rng);
        try std.testing.expectApproxEqAbs(1.0, length(dir), 1e-9);

        const i = @as(f64, @floatFromInt(cell / ProjectionMap.phi_cells));
        const j = @as(f64, @floatFromInt(cell % ProjectionMap.phi_cells));

        // Polar angle: cells are uniform in cos(theta), which is just dir.y.
        try std.testing.expect(dir[1] <= 1.0 - 2.0 * i / theta_f + 1e-12);
        try std.testing.expect(dir[1] >= 1.0 - 2.0 * (i + 1.0) / theta_f - 1e-12);

        // Azimuth: atan2 returns (-pi, pi], so shift it into [0, 2pi).
        var phi = std.math.atan2(dir[2], dir[0]);
        if (phi < 0.0) phi += 2.0 * std.math.pi;
        try std.testing.expect(phi >= 2.0 * std.math.pi * j / phi_f - 1e-9);
        try std.testing.expect(phi <= 2.0 * std.math.pi * (j + 1.0) / phi_f + 1e-9);
    }
}

test "projection map only marks directions that reach specular geometry" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(11);
    const rng = prng.random();

    var diffuse_only = [_]Primitive{
        Primitive{ .sphere = Sphere.init(Point3{ 0, -1000, 0 }, 1000, Material.lambertian(Color{ 0.5, 0.5, 0.5 })) },
    };
    const world_diffuse = try BVH.init(allocator, &diffuse_only);
    defer world_diffuse.deinit();

    const no_targets = try ProjectionMap.init(allocator, Point3{ 0, 5, 0 }, world_diffuse, rng);
    defer no_targets.deinit();
    try std.testing.expectEqual(@as(usize, 0), no_targets.cells.len);

    var with_glass = [_]Primitive{
        Primitive{ .sphere = Sphere.init(Point3{ 0, -1000, 0 }, 1000, Material.lambertian(Color{ 0.5, 0.5, 0.5 })) },
        Primitive{ .sphere = Sphere.init(Point3{ 0, 2, 0 }, 1.0, Material.dielectric(1.5)) },
    };
    const world_glass = try BVH.init(allocator, &with_glass);
    defer world_glass.deinit();

    const targets = try ProjectionMap.init(allocator, Point3{ 0, 5, 0 }, world_glass, rng);
    defer targets.deinit();

    // The sphere is straight below the light and covers a small part of the
    // sphere of directions, so emission should be aimed at a small subset.
    try std.testing.expect(targets.cells.len > 0);
    try std.testing.expect(targets.sphereFraction() < 0.25);
}

test "photon map only stores photons that arrived via a specular bounce" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(3);
    const rng = prng.random();

    const ground = Primitive{ .sphere = Sphere.init(Point3{ 0, -1000, 0 }, 1000, Material.lambertian(Color{ 0.5, 0.5, 0.5 })) };
    const straight_down = Ray.init(Point3{ 0, 5, 0 }, Vec3{ 0, -1, 0 });
    const power = Color{ 1, 1, 1 };

    var photons: [64]Photon = undefined;

    // L -> D only: the path tracer already accounts for this light, so the
    // caustic map must stay empty.
    var diffuse_only = [_]Primitive{ground};
    const world_diffuse = try BVH.init(allocator, &diffuse_only);
    defer world_diffuse.deinit();

    var diffuse_count: usize = 0;
    for (0..16) |_| {
        tracePhoton(straight_down, world_diffuse, photon_max_bounces, power, 0, &photons, &diffuse_count, photons.len, rng);
    }
    try std.testing.expectEqual(@as(usize, 0), diffuse_count);

    // L -> S -> D: the same ray now refracts through glass before landing on
    // the ground, which is exactly what a caustic map should hold.
    var with_glass = [_]Primitive{
        ground,
        Primitive{ .sphere = Sphere.init(Point3{ 0, 2, 0 }, 1.0, Material.dielectric(1.5)) },
    };
    const world_glass = try BVH.init(allocator, &with_glass);
    defer world_glass.deinit();

    var caustic_count: usize = 0;
    for (0..16) |_| {
        tracePhoton(straight_down, world_glass, photon_max_bounces, power, 0, &photons, &caustic_count, photons.len, rng);
    }
    try std.testing.expect(caustic_count > 0);

    // Dielectrics do not absorb, so the stored photons carry the full power.
    for (photons[0..caustic_count]) |photon| {
        try std.testing.expectEqual(power, photon.power);
    }
}

test "photon tracing uses the geometric side of a smooth dielectric" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(17);
    const rng = prng.random();

    const tilted = unitVector(Vec3{ 0.8, -0.6, 0 });
    var primitives = [_]Primitive{
        Primitive{ .triangle = Triangle.init(
            Point3{ -10, 0, -10 },
            Point3{ -10, 0, 10 },
            Point3{ 10, 0, -10 },
            Material.lambertian(Color{ 1, 1, 1 }),
        ) },
        Primitive{ .triangle = Triangle.initWithNormals(
            Point3{ -1, 1, -1 },
            Point3{ -1, 1, 1 },
            Point3{ 1, 1, -1 },
            tilted,
            tilted,
            tilted,
            Material.dielectric(1.5),
        ) },
    };
    const world = try BVH.init(allocator, &primitives);
    defer world.deinit();

    const ray = Ray.init(Point3{ -0.4, 2, -0.4 }, Vec3{ 0, -1, 0 });
    var photons: [64]Photon = undefined;
    var photon_count: usize = 0;

    // The shading normal points the wrong way, but the triangle's own normal
    // points up. A correctly entering photon is overwhelmingly transmitted
    // and should reach the diffuse floor. The old photon-only refraction code
    // treated it as exiting, forced total internal reflection, and stored none.
    for (0..photons.len) |_| {
        tracePhoton(ray, world, photon_max_bounces, Color{ 1, 1, 1 }, 0, &photons, &photon_count, photons.len, rng);
        if (photon_count > 0) break;
    }

    try std.testing.expect(photon_count > 0);
}

test "radiance estimate applies the lambertian brdf" {
    const allocator = std.testing.allocator;

    var map = try PhotonMap.init(allocator, 4, Point3{ -1, -1, -1 }, Point3{ 1, 1, 1 }, 4);
    defer map.deinit();

    const power = Color{ 0.5, 0.25, 0.125 };
    map.photons[0] = Photon{ .position = Point3{ 0, 0, 0 }, .direction = Vec3{ 0, -1, 0 }, .power = power };
    try map.buildGrid(1);

    const radius = 0.2;
    const albedo = Color{ 0.8, 0.4, 0.2 };
    const estimate = map.estimateRadiance(Point3{ 0, 0, 0 }, Vec3{ 0, 1, 0 }, albedo, radius);

    // Flux over the gather disk, turned into radiance by the BRDF (albedo / pi).
    const expected = div(mulVec(power, albedo), std.math.pi * radius * radius * std.math.pi);
    inline for (0..3) |channel| {
        try std.testing.expectApproxEqRel(expected[channel], estimate[channel], 1e-12);
    }

    // The estimate is tinted by the surface: a grey surface reflects less of the
    // red channel than a red one does.
    const grey = map.estimateRadiance(Point3{ 0, 0, 0 }, Vec3{ 0, 1, 0 }, Color{ 0.5, 0.5, 0.5 }, radius);
    const red = map.estimateRadiance(Point3{ 0, 0, 0 }, Vec3{ 0, 1, 0 }, Color{ 1.0, 0.1, 0.1 }, radius);
    try std.testing.expect(red[0] > grey[0]);
    try std.testing.expect(red[2] < grey[2]);

    // A photon arriving from behind the surface is not part of the estimate.
    const backside = map.estimateRadiance(Point3{ 0, 0, 0 }, Vec3{ 0, -1, 0 }, albedo, radius);
    try std.testing.expectEqual(Color{ 0, 0, 0 }, backside);
}

test "aiming emission redistributes the light power instead of adding energy" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(5);
    const rng = prng.random();

    var primitives = [_]Primitive{
        Primitive{ .sphere = Sphere.init(Point3{ 0, -1000, 0 }, 1000, Material.lambertian(Color{ 0.5, 0.5, 0.5 })) },
        Primitive{ .sphere = Sphere.init(Point3{ 0, 2, 0 }, 1.0, Material.dielectric(1.5)) },
    };
    const world = try BVH.init(allocator, &primitives);
    defer world.deinit();

    const light = Light.pointLight(Point3{ 0, 5, 0 }, Color{ 1, 1, 1 }, 1000.0);

    const projection = try ProjectionMap.init(allocator, light.position, world, rng);
    defer projection.deinit();

    var map = try PhotonMap.init(allocator, 4096, Point3{ -15, -5, -15 }, Point3{ 15, 15, 15 }, 32);
    defer map.deinit();

    const emitted: u32 = 4096;
    const stored = emitPhotonsFromLight(light, world, &map, emitted, projection, rng);
    try std.testing.expect(stored > 0);

    // Every photon stands for the light's power over the aimed solid angle, so
    // the flux stored can never exceed what the light emits into it.
    var flux: f64 = 0;
    for (map.photons[0..stored]) |photon| flux += photon.power[0];
    try std.testing.expect(flux <= light.power * projection.sphereFraction() + 1e-9);
}

// ============================================================================
// Tests - Scenes, Lights and Placement
// ============================================================================

test "the scene registry answers only for names it knows" {
    try std.testing.expect(findScene("no-such-scene") == null);

    // A typo here would break every run that does not pass --scene.
    const fallback = findScene(default_scene_name);
    try std.testing.expect(fallback != null);
    try std.testing.expectEqualStrings(default_scene_name, fallback.?.name);

    for (&scenes) |scene| {
        try std.testing.expect(scene.name.len > 0);
        try std.testing.expect(scene.description.len > 0);

        const found = findScene(scene.name);
        try std.testing.expect(found != null);
        try std.testing.expectEqualStrings(scene.name, found.?.name);
    }

    // Names have to be unique, or findScene quietly returns the first of them
    // and one scene becomes unreachable from the command line.
    for (&scenes, 0..) |scene, i| {
        for (scenes[i + 1 ..]) |other| {
            try std.testing.expect(!std.mem.eql(u8, scene.name, other.name));
        }
    }
}

test "every registered fetched model is in the manifest" {
    // Embedded rather than read at run time: this is a question about the
    // repository, not about what happens to be on this machine. Model-backed
    // scenes declare their fetched paths in the scene registry; the test walks
    // that metadata instead of maintaining a separate hard-coded model list.
    // Static interprocedural detection of paths hidden inside build functions
    // is the unavoidable limitation here, so the required registry field is
    // the compile-time guard that every registered scene must acknowledge.
    const manifest = @embedFile("models_manifest");
    const prefix = "models/";

    var registered_count: usize = 0;
    for (&scenes) |scene| {
        for (scene.fetched_model_paths) |path| {
            registered_count += 1;
            try std.testing.expect(std.mem.startsWith(u8, path, prefix));
            const filename = path[prefix.len..];

            var listed = false;
            var lines = std.mem.splitScalar(u8, manifest, '\n');
            while (lines.next()) |line| {
                if (line.len == 0 or line[0] == '#') continue;
                var fields = std.mem.splitScalar(u8, line, '\t');
                const name = fields.next() orelse continue;
                if (std.mem.eql(u8, std.mem.trim(u8, name, " \r"), filename)) {
                    // A url and a checksum, or `make models` cannot act on it.
                    const url = fields.next() orelse return error.ManifestEntryMissingUrl;
                    const sum = std.mem.trim(u8, fields.next() orelse return error.ManifestEntryMissingChecksum, " \r");
                    try std.testing.expect(url.len > 0);
                    try std.testing.expectEqual(@as(usize, 64), sum.len);
                    for (sum) |c| {
                        try std.testing.expect((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'));
                    }
                    listed = true;
                    break;
                }
            }

            if (!listed) {
                std.debug.print("scene '{s}' uses model '{s}', but it is not in models/manifest.tsv\n", .{ scene.name, filename });
                return error.ModelNotInManifest;
            }
        }
    }

    try std.testing.expect(registered_count > 0);
}

test "a light emits from one face and scatters nothing" {
    const material = Material.diffuseLight(Color{ 1.0, 0.5, 0.25 }, 4.0);

    try std.testing.expectEqual(Color{ 4.0, 2.0, 1.0 }, material.emitted(true));
    try std.testing.expectEqual(Color{ 0, 0, 0 }, material.emitted(false));

    var prng = std.Random.DefaultPrng.init(1);
    var scattered: Ray = undefined;
    var attenuation: Color = undefined;
    const rec = HitRecord{
        .point = Point3{ 0, 0, 0 },
        .normal = Vec3{ 0, 1, 0 },
        .geometric_normal = Vec3{ 0, 1, 0 },
        .material = material,
        .t = 1.0,
        .front_face = true,
        .geometric_front_face = true,
    };
    try std.testing.expect(!material.scatter(
        Ray.init(Point3{ 0, 1, 0 }, Vec3{ 0, -1, 0 }),
        rec,
        &attenuation,
        &scattered,
        prng.random(),
    ));
}

test "glass takes its side from the surface, not from an interpolated normal" {
    // Wound so the triangle's own normal points up, and given vertex normals
    // tilted far below its own plane -- the situation smooth shading creates at
    // a silhouette on a scanned mesh, exaggerated until it is unambiguous.
    const tilted = unitVector(Vec3{ 0.8, -0.6, 0 });
    const glass = Material.dielectric(1.5);
    const triangle = Triangle.initWithNormals(
        Point3{ -1, 0, -1 },
        Point3{ -1, 0, 1 },
        Point3{ 1, 0, -1 },
        tilted,
        tilted,
        tilted,
        glass,
    );

    // Straight down, so the ray meets the real surface square on. Whatever the
    // shading normal claims, light arriving perpendicular to a sheet of glass
    // goes through it very nearly undeviated.
    const ray = Ray.init(Point3{ -0.4, 1, -0.4 }, Vec3{ 0, -1, 0 });
    var rec: HitRecord = undefined;
    try std.testing.expect(triangle.hit(ray, Interval{ .min = 0.001, .max = 100 }, &rec));

    // The setup is only interesting if the two normals really do disagree: the
    // ray is entering the glass, and the shading normal denies it.
    try std.testing.expect(rec.geometric_front_face);
    try std.testing.expect(!rec.front_face);

    // The old implementation made a Fresnel decision about the tilted shading
    // normal, then could reject that answer and make a second Fresnel decision
    // about the geometric normal. The two decisions multiplied their reflection
    // probabilities and made this nearly-lossless transition reflect only 0.2%
    // of the time instead of the normal-incidence 4% Fresnel result.
    var prng = std.Random.DefaultPrng.init(7);
    const rng = prng.random();

    const straight_through = neg(rec.geometric_normal);
    var passed_through: u32 = 0;
    var reflected: u32 = 0;
    const trials = 4096;
    for (0..trials) |_| {
        var scattered: Ray = undefined;
        var attenuation: Color = undefined;
        try std.testing.expect(glass.scatter(ray, rec, &attenuation, &scattered, rng));

        // Within 45 degrees of undeviated. The wrong-normal answer sits at 74
        // degrees, so there is no overlap to argue about.
        if (dot(unitVector(scattered.direction), straight_through) > 0.7) passed_through += 1;
        if (dot(unitVector(scattered.direction), rec.geometric_normal) > 0.7) reflected += 1;
    }

    try std.testing.expect(passed_through > trials * 9 / 10);

    // At normal incidence Schlick reflectance is about 4% for IOR 1.5.
    // Tight enough to catch a second Fresnel draw, but loose enough for random
    // variation over 4096 trials.
    const reflection_fraction = @as(f64, @floatFromInt(reflected)) / @as(f64, @floatFromInt(trials));
    try std.testing.expect(reflection_fraction > 0.02);
    try std.testing.expect(reflection_fraction < 0.07);
}

test "probe coordinates are checked against camera image bounds" {
    const camera = Camera.init(
        Point3{ 0, 0, 0 },
        Point3{ 0, 0, -1 },
        Vec3{ 0, 1, 0 },
        40.0,
        16.0 / 9.0,
        100,
        0.0,
        10.0,
    );

    try probeInBounds(camera, 0, 0);
    try probeInBounds(camera, 99, camera.image_height - 1);
    try std.testing.expectError(error.ProbeOutOfBounds, probeInBounds(camera, 100, 0));
    try std.testing.expectError(error.ProbeOutOfBounds, probeInBounds(camera, 0, camera.image_height));
}

test "probe totals and JSON serialization use representative in-memory stats" {
    var spread = SampleSpread{};
    spread.add(Color{ 1, 1, 1 });
    spread.add(Color{ 1, 1, 1 });
    spread.add(Color{ 4, 4, 4 });

    const totals = ProbeTotals.fromSpread(spread, 1, 2, 1, 1, 3);
    try std.testing.expectEqual(@as(u32, 3), totals.sample_count);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), totals.mean_radiance, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), totals.max_radiance, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), totals.peak_to_mean_ratio, 1e-12);
    try std.testing.expect(totals.relative_deviation > 0.7);
    try std.testing.expect(totals.relative_deviation < 0.71);

    const surfaces = [_]ProbeSurface{
        .{
            .t = 0.75,
            .material = "dielectric",
            .kind = "refracted",
            .shading_front_face = false,
            .geometric_front_face = true,
            .normal_agreement = 0.995,
            .transmitted = true,
            .scattered = true,
        },
    };
    const samples = [_]ProbeSample{
        .{ .index = 0, .bounces = 2, .radiance = 1.0, .ending = "absorbed", .outlier = false, .trace_surfaces = surfaces[0..] },
        .{ .index = 1, .bounces = 3, .radiance = 4.0, .ending = "escaped_to_background", .outlier = true, .trace_surfaces = surfaces[0..] },
    };

    const report = ProbeReport{
        .pixel = .{ .x = 320, .y = 165 },
        .sample_count = totals.sample_count,
        .mean_radiance = totals.mean_radiance,
        .max_radiance = totals.max_radiance,
        .relative_deviation = totals.relative_deviation,
        .peak_to_mean_ratio = totals.peak_to_mean_ratio,
        .firefly_outlier_count = totals.firefly_outlier_count,
        .roulette_termination_count = totals.roulette_termination_count,
        .roulette_killed_black_count = totals.roulette_killed_black_count,
        .depth_termination_count = totals.depth_termination_count,
        .normal_disagreement_count = totals.normal_disagreement_count,
        .normal_disagreement_scope = "representative test",
        .normal_fields = .{
            .shading_front_face = "shading side",
            .geometric_front_face = "geometric side",
            .normal_agreement = "shading dot geometric",
        },
        .samples = samples[0..],
    };

    const json = try std.json.Stringify.valueAlloc(std.testing.allocator, report, .{});
    defer std.testing.allocator.free(json);

    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, json, .{});
    defer parsed.deinit();
    const root = parsed.value.object;

    try std.testing.expectEqual(@as(i64, 3), root.get("sample_count").?.integer);
    try std.testing.expectEqual(@as(i64, 1), root.get("firefly_outlier_count").?.integer);
    try std.testing.expectEqual(@as(i64, 2), root.get("roulette_termination_count").?.integer);
    try std.testing.expectEqual(@as(i64, 1), root.get("depth_termination_count").?.integer);
    try std.testing.expectEqual(@as(i64, 3), root.get("normal_disagreement_count").?.integer);

    const json_samples = root.get("samples").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), json_samples.len);
    try std.testing.expectEqual(@as(i64, 3), json_samples[1].object.get("bounces").?.integer);
    try std.testing.expectEqualStrings("escaped_to_background", json_samples[1].object.get("ending").?.string);

    const first_surfaces = json_samples[0].object.get("trace_surfaces").?.array.items;
    try std.testing.expectEqual(@as(usize, 1), first_surfaces.len);
    const surface = first_surfaces[0].object;
    try std.testing.expectEqualStrings("dielectric", surface.get("material").?.string);
    try std.testing.expectEqual(false, surface.get("shading_front_face").?.bool);
    try std.testing.expectEqual(true, surface.get("geometric_front_face").?.bool);
}

test "heatColor saturates at the red endpoint" {
    try std.testing.expectEqual(Color{ 0, 0, 0 }, heatColor(0.0));
    try std.testing.expectEqual(Color{ 1, 0, 0 }, heatColor(1.0));
}

test "adaptive sampling respects minimum maximum and threshold" {
    const config = AdaptiveSampling{
        .enabled = true,
        .minimum = 2,
        .maximum = 5,
        .threshold = 0.01,
    };
    try std.testing.expect(config.isValid(5));

    var variable = SampleSpread{};
    try std.testing.expect(config.shouldContinue(variable));
    variable.add(Color{ 1, 1, 1 });
    try std.testing.expect(config.shouldContinue(variable));
    variable.add(Color{ 0, 0, 0 });
    try std.testing.expect(config.shouldContinue(variable));

    while (variable.count < config.maximum) variable.add(Color{ 0.5, 0.5, 0.5 });
    try std.testing.expect(!config.shouldContinue(variable));

    try std.testing.expect(!(AdaptiveSampling{
        .enabled = true,
        .minimum = 0,
        .maximum = 5,
        .threshold = 0.01,
    }).isValid(5));
    try std.testing.expect(!(AdaptiveSampling{
        .enabled = true,
        .minimum = 6,
        .maximum = 5,
        .threshold = 0.01,
    }).isValid(5));
}

test "adaptive threshold stops exactly at the threshold boundary" {
    const config = AdaptiveSampling{
        .enabled = true,
        .minimum = 2,
        .maximum = 5,
        .threshold = 0.5,
    };
    var spread = SampleSpread{};
    spread.add(Color{ 1, 1, 1 });
    spread.add(Color{ 3, 3, 3 });

    try std.testing.expectEqual(@as(f64, 0.5), spread.relativeDeviation());
    try std.testing.expect(!config.shouldContinue(spread));
}

test "adaptive thresholds reject negative NaN and infinite values" {
    try std.testing.expect(!(AdaptiveSampling{
        .enabled = true,
        .minimum = 1,
        .maximum = 5,
        .threshold = -0.01,
    }).isValid(5));
    try std.testing.expect(!(AdaptiveSampling{
        .enabled = true,
        .minimum = 1,
        .maximum = 5,
        .threshold = std.math.nan(f64),
    }).isValid(5));
    try std.testing.expect(!(AdaptiveSampling{
        .enabled = true,
        .minimum = 1,
        .maximum = 5,
        .threshold = std.math.inf(f64),
    }).isValid(5));
    try std.testing.expect(!(AdaptiveSampling{
        .enabled = true,
        .minimum = 1,
        .maximum = 5,
        .threshold = -std.math.inf(f64),
    }).isValid(5));
}

test "adaptive bounds enforce the fixed sample budget" {
    try std.testing.expect((AdaptiveSampling{
        .enabled = true,
        .minimum = 10,
        .maximum = 20,
        .threshold = 0.05,
    }).isValid(20));
    try std.testing.expect((AdaptiveSampling{
        .enabled = true,
        .minimum = 20,
        .maximum = 20,
        .threshold = 0.05,
    }).isValid(20));
    try std.testing.expect(!(AdaptiveSampling{
        .enabled = true,
        .minimum = 21,
        .maximum = 21,
        .threshold = 0.05,
    }).isValid(20));
    try std.testing.expect(!(AdaptiveSampling{
        .enabled = true,
        .minimum = 10,
        .maximum = 21,
        .threshold = 0.05,
    }).isValid(20));
    try std.testing.expect(!(AdaptiveSampling{
        .enabled = true,
        .minimum = 11,
        .maximum = 10,
        .threshold = 0.05,
    }).isValid(20));
}

test "averageRenderedPixel divides accumulated RGB by sample count" {
    const averaged = averageRenderedPixel(.{ .color = Color{ 12, 6, 3 }, .samples = 3 });

    try std.testing.expectApproxEqAbs(@as(f64, 4), averaged[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2), averaged[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1), averaged[2], 1e-12);

    const fixed = averageRenderedPixel(.{ .color = Color{ 21, 14, 7 }, .samples = 7 });
    const adaptive = averageRenderedPixel(.{ .color = Color{ 12, 6, 3 }, .samples = 3 });
    try std.testing.expectApproxEqAbs(@as(f64, 3), fixed[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2), fixed[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1), fixed[2], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 4), adaptive[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2), adaptive[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1), adaptive[2], 1e-12);
}

test "4-lane ray packets match scalar AABB hit behavior" {
    const box = AABB.init(
        Interval{ .min = -1.0, .max = 1.0 },
        Interval{ .min = -1.0, .max = 1.0 },
        Interval{ .min = -1.0, .max = 1.0 },
    );

    const rays = [_]Ray{
        Ray.init(Point3{ -1.5, 0, -3 }, Vec3{ 0, 0, 1 }),
        Ray.init(Point3{ -0.5, 0, -3 }, Vec3{ 0, 0, 1 }),
        Ray.init(Point3{ 0.5, 0, -3 }, Vec3{ 0, 0, 1 }),
        Ray.init(Point3{ 1.5, 0, -3 }, Vec3{ 0, 0, 1 }),
    };
    const packet = RayPacket4.init(rays);

    var ray_intervals: [4]Interval = undefined;
    const interval = Interval{ .min = 0.001, .max = std.math.inf(f64) };
    inline for (0..4) |lane| {
        ray_intervals[lane] = interval;
    }

    const packet_mask = box.hitPacket4(packet, ray_intervals, packet.active_mask);
    try std.testing.expectEqual(@as(u32, 0), packet_mask & 1);
    try std.testing.expectEqual(@as(u32, 2), packet_mask & 2);
    try std.testing.expectEqual(@as(u32, 4), packet_mask & 4);
    try std.testing.expectEqual(@as(u32, 0), packet_mask & 8);

    inline for (0..4) |lane| {
        try std.testing.expectEqual(box.hit(rays[lane], interval), (packet_mask & (@as(u32, 1) << @intCast(lane))) != 0);
    }
}

test "4-lane ray packets match scalar BVH hits with inactive lanes" {
    var primitives = [_]Primitive{
        Primitive{ .sphere = Sphere.init(Point3{ -0.5, 0, 0 }, 0.5, Material.lambertian(Color{ 0.5, 0.5, 0.5 })) },
        Primitive{ .sphere = Sphere.init(Point3{ 0.5, 0, 0 }, 0.5, Material.lambertian(Color{ 0.5, 0.5, 0.5 })) },
    };

    const world = try BVH.init(std.testing.allocator, &primitives);
    defer world.deinit();

    const rays = [_]Ray{
        Ray.init(Point3{ -2.0, 0, -3 }, Vec3{ 0, 0, 1 }),
        Ray.init(Point3{ -0.5, 0, -3 }, Vec3{ 0, 0, 1 }),
        Ray.init(Point3{ 2.0, 0, -3 }, Vec3{ 0, 0, 1 }),
        Ray.init(Point3{ 0.5, 0, -3 }, Vec3{ 0, 0, 1 }),
    };

    var packet = RayPacket4.init(rays);
    packet.active_mask = 0b1010;

    const interval = Interval{ .min = 0.001, .max = std.math.inf(f64) };
    const packet_hit = world.hitPacket4(packet, interval);

    inline for (0..4) |lane| {
        var scalar_rec: HitRecord = undefined;
        const scalar_hit = world.hit(rays[lane], interval, &scalar_rec);
        const lane_should_be_active = packet.isLaneActive(lane);
        const packet_lane_hit = (packet_hit.hit_mask & (@as(u32, 1) << @intCast(lane))) != 0;

        if (lane_should_be_active) {
            try std.testing.expectEqual(scalar_hit, packet_lane_hit);
            if (scalar_hit and packet_lane_hit) {
                try std.testing.expectApproxEqAbs(scalar_rec.t, packet_hit.records[lane].t, 1e-12);
            }
        } else {
            try std.testing.expect(!packet_lane_hit);
        }
    }
}

test "fixed and adaptive RenderedPixel preserve their sample counts" {
    const primitives: []Primitive = &.{};
    const world = try BVH.init(std.testing.allocator, primitives);
    const ctx = RenderContext{
        .world = world,
        .background = .{ .solid = Color{ 0.5, 0.5, 0.5 } },
    };
    const camera = Camera.init(
        Point3{ 0, 0, 0 },
        Point3{ 0, 0, -1 },
        Point3{ 0, 1, 0 },
        90,
        1,
        1,
        0,
        1,
    );
    var prng = std.Random.DefaultPrng.init(123);

    const fixed = renderPixel(
        ctx,
        camera,
        0,
        0,
        7,
        prng.random(),
        .off,
        AdaptiveSampling{ .enabled = false, .minimum = 1, .maximum = 7, .threshold = 0.05 },
    );
    try std.testing.expectEqual(@as(u32, 7), fixed.samples);
    const fixed_average = averageRenderedPixel(fixed);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), fixed_average[0], 1e-12);

    const adaptive = renderPixel(
        ctx,
        camera,
        0,
        0,
        7,
        prng.random(),
        .off,
        AdaptiveSampling{ .enabled = true, .minimum = 3, .maximum = 7, .threshold = 0.05 },
    );
    try std.testing.expectEqual(@as(u32, 3), adaptive.samples);
    const adaptive_average = averageRenderedPixel(adaptive);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), adaptive_average[0], 1e-12);
}

test "adaptive sampling converges quickly for zero-radiance pixels" {
    const config = AdaptiveSampling{
        .enabled = true,
        .minimum = 4,
        .maximum = 64,
        .threshold = 0.05,
    };
    var spread = SampleSpread{};

    while (spread.count < config.minimum) spread.add(Color{ 0, 0, 0 });

    try std.testing.expectEqual(@as(f64, 0), spread.relativeDeviation());
    try std.testing.expect(!config.shouldContinue(spread));
}

test "adaptive sampling converges at minimum for unusually bright zero-variance pixels" {
    const config = AdaptiveSampling{
        .enabled = true,
        .minimum = 4,
        .maximum = 64,
        .threshold = 0.05,
    };
    var spread = SampleSpread{};

    while (spread.count < config.minimum) spread.add(Color{ 1_000_000, 500_000, 250_000 });

    try std.testing.expect(spread.mean() > 0);
    try std.testing.expect(spread.relativeDeviation() < 1e-12);
    try std.testing.expect(!config.shouldContinue(spread));
}

test "bendRay reports transmission that matches the side it sent the ray to" {
    // The dielectric branch uses the geometric normal for the whole decision;
    // this sweep checks that the `transmitted` flag agrees with the side of the
    // geometric surface the resulting direction landed on.
    var prng = std.Random.DefaultPrng.init(11);
    const rng = prng.random();

    const n = Vec3{ 0, 1, 0 };
    for ([_]f64{ 1.0 / 1.5, 1.5, 1.0 / 2.4, 2.4 }) |ri| {
        for (0..64) |i| {
            // Sweep from near-perpendicular to grazing, which is where total
            // internal reflection takes over.
            const slant = 0.02 + 3.0 * (@as(f64, @floatFromInt(i)) / 63.0);
            const incoming = unitVector(Vec3{ slant, -1, slant * 0.4 });

            const bent = bendRay(incoming, n, ri, rng);
            const side = dot(bent.direction, n);

            if (bent.transmitted) {
                try std.testing.expect(side < 0);
            } else {
                try std.testing.expect(side > 0);
            }
        }
    }
}

test "dielectric enters and exits across the geometric far side" {
    const glass = Material.dielectric(1.5);
    const sphere = Sphere.init(Point3{ 0, 0, 0 }, 1.0, glass);

    var enter_rec: HitRecord = undefined;
    try std.testing.expect(sphere.hit(
        Ray.init(Point3{ 0, 0, -3 }, Vec3{ 0, 0, 1 }),
        Interval{ .min = 0.001, .max = 100 },
        &enter_rec,
    ));
    try std.testing.expect(enter_rec.geometric_front_face);

    var exit_rec: HitRecord = undefined;
    try std.testing.expect(sphere.hit(
        Ray.init(Point3{ 0, 0, -1 }, Vec3{ 0, 0, 1 }),
        Interval{ .min = 0.001, .max = 100 },
        &exit_rec,
    ));
    try std.testing.expect(!exit_rec.geometric_front_face);

    var prng = std.Random.DefaultPrng.init(19);
    const rng = prng.random();

    var entered_through: u32 = 0;
    var exited_through: u32 = 0;
    var entering_reflections: u32 = 0;
    var exiting_reflections: u32 = 0;
    for (0..1024) |_| {
        var entering_scattered: Ray = undefined;
        var entering_attenuation: Color = undefined;
        try std.testing.expect(glass.scatter(
            Ray.init(Point3{ 0, 0, -3 }, Vec3{ 0, 0, 1 }),
            enter_rec,
            &entering_attenuation,
            &entering_scattered,
            rng,
        ));

        const entering_normal_side = dot(entering_scattered.direction, enter_rec.geometric_normal);
        if (entering_normal_side < 0) {
            entered_through += 1;
        } else {
            entering_reflections += 1;
            try std.testing.expect(entering_normal_side > 0.999);
        }

        var exiting_scattered: Ray = undefined;
        var exiting_attenuation: Color = undefined;
        try std.testing.expect(glass.scatter(
            Ray.init(Point3{ 0, 0, -1 }, Vec3{ 0, 0, 1 }),
            exit_rec,
            &exiting_attenuation,
            &exiting_scattered,
            rng,
        ));

        const exiting_normal_side = dot(exiting_scattered.direction, exit_rec.geometric_normal);
        if (exiting_normal_side < 0) {
            exited_through += 1;
            try std.testing.expect(exiting_normal_side < -0.999);
        } else {
            exiting_reflections += 1;
            try std.testing.expect(exiting_normal_side > 0.999);
        }
    }

    try std.testing.expect(entered_through > 0);
    try std.testing.expect(exited_through > 0);
    try std.testing.expect(entering_reflections > 0);
    try std.testing.expect(exiting_reflections > 0);
}

test "dielectric reflection stays on the geometric near side" {
    const n = Vec3{ 0, 1, 0 };
    const incoming = unitVector(Vec3{ 0.25, -1, 0 });

    var prng = std.Random.DefaultPrng.init(23);
    const rng = prng.random();

    var reflection_count: u32 = 0;
    for (0..256) |_| {
        const bent = bendRay(incoming, n, 1.0 / 1.5, rng);
        if (!bent.transmitted) {
            reflection_count += 1;
            try std.testing.expect(dot(bent.direction, n) > 0.0);
            try std.testing.expect(dot(bent.direction, incoming) < 0.0);
        }
    }
    try std.testing.expect(reflection_count > 0);
}

test "dielectric exiting ray at grazing incidence has total internal reflection" {
    const n = Vec3{ 0, -1, 0 };
    const incoming = unitVector(Vec3{ 0.9, 0.435, 0 });

    var prng = std.Random.DefaultPrng.init(29);
    const rng = prng.random();

    for (0..128) |_| {
        const bent = bendRay(incoming, n, 1.5, rng);
        try std.testing.expect(!bent.transmitted);
        try std.testing.expect(dot(bent.direction, n) > 0.0);

        const cos_refl = dot(unitVector(bent.direction), n);
        try std.testing.expect(cos_refl > 0.0);
    }
}

test "scatter maps entering and exiting dielectric ratios reciprocally" {
    for ([_]f64{ 1.0, 1.5, 2.4 }) |ior| {
        const entering = dielectricIorRatio(ior, true);
        const exiting = dielectricIorRatio(ior, false);

        try std.testing.expectApproxEqAbs(1.0 / ior, entering, 1e-12);
        try std.testing.expectApproxEqAbs(ior, exiting, 1e-12);
        try std.testing.expectApproxEqAbs(entering * exiting, 1.0, 1e-12);

        const incident = unitVector(Vec3{ 0.35, -1, 0 });
        const n = Vec3{ 0, 1, 0 };
        const transmitted = refract(incident, n, entering);

        try std.testing.expect(transmitted[1] < 0.0);
        const recovered = refract(transmitted, n, exiting);
        try std.testing.expectApproxEqAbs(recovered[0], incident[0], 1e-12);
        try std.testing.expectApproxEqAbs(recovered[1], incident[1], 1e-12);

        var prng = std.Random.DefaultPrng.init(@as(u64, @intFromFloat(ior * 1000)));
        const rng = prng.random();

        // Keep the shading side deliberately contradictory. Only the
        // geometric side may choose entering versus exiting IOR mapping.
        const enter_rec = HitRecord{
            .point = Point3{ 0, 0, -1 },
            .normal = Vec3{ 0, 1, 0 },
            .geometric_normal = Vec3{ 0, 0, -1 },
            .material = Material.dielectric(ior),
            .t = 1.0,
            .front_face = false,
            .geometric_front_face = true,
        };
        var entering_scattered: Ray = undefined;
        var entering_attenuation: Color = undefined;
        try std.testing.expect(Material.dielectric(ior).scatter(
            Ray.init(Point3{ 0, 0, -3 }, Vec3{ 0, 0, 1 }),
            enter_rec,
            &entering_attenuation,
            &entering_scattered,
            rng,
        ));

        const exit_rec = HitRecord{
            .point = Point3{ 0, 0, 1 },
            .normal = Vec3{ 0, 1, 0 },
            .geometric_normal = Vec3{ 0, 0, -1 },
            .material = Material.dielectric(ior),
            .t = 1.0,
            .front_face = true,
            .geometric_front_face = false,
        };
        var exiting_scattered: Ray = undefined;
        var exiting_attenuation: Color = undefined;
        try std.testing.expect(Material.dielectric(ior).scatter(
            Ray.init(Point3{ 0, 0, -1 }, Vec3{ 0, 0, 1 }),
            exit_rec,
            &exiting_attenuation,
            &exiting_scattered,
            rng,
        ));

        // Transmission is on the geometric far side; reflection is on the near
        // side. The assertions cover whichever outcome this seeded Fresnel draw
        // produces, while the ratio helper assertions cover both mappings.
        if (dot(entering_scattered.direction, enter_rec.geometric_normal) < 0) {
            try std.testing.expect(entering_scattered.direction[2] > 0);
        } else {
            try std.testing.expect(dot(entering_scattered.direction, enter_rec.geometric_normal) > 0);
        }
        if (dot(exiting_scattered.direction, exit_rec.geometric_normal) < 0) {
            try std.testing.expect(exiting_scattered.direction[2] > 0);
        } else {
            try std.testing.expect(dot(exiting_scattered.direction, exit_rec.geometric_normal) > 0);
        }
    }
}

test "dielectric Fresnel splitting conserves energy and has no overlap" {
    const n = Vec3{ 0, 1, 0 };

    // Normal incidence through air/glass has R=4% and T=96% for IOR 1.5.
    const normal = splitAtDielectric(Vec3{ 0, -1, 0 }, n, 1.0 / 1.5);
    try std.testing.expectApproxEqAbs(normal.reflectance, 0.04, 1e-6);
    try std.testing.expectApproxEqAbs(normal.transmittance, 0.96, 1e-6);
    try std.testing.expectApproxEqAbs(normal.reflectance + normal.transmittance, 1.0, 1e-12);
    try std.testing.expect(!normal.reflected.transmitted);
    try std.testing.expect(normal.transmitted.transmitted);

    // Evaluating both complementary lobes gives unit radiance for unit incident
    // radiance, while a random Fresnel branch would have the corresponding
    // variance rather than silently discarding it.
    const split_radiance = normal.reflectance + normal.transmittance;
    try std.testing.expectApproxEqAbs(1.0, split_radiance, 1e-12);

    // Total internal reflection has exactly one lobe: reflection is full
    // strength and transmission is zero, never a silently altered refraction.
    const inside = unitVector(Vec3{ 0.9, 0.435, 0 });
    const tir = splitAtDielectric(inside, n, 1.5);
    try std.testing.expectApproxEqAbs(1.0, tir.reflectance, 1e-12);
    try std.testing.expectEqual(@as(f64, 0.0), tir.transmittance);
    try std.testing.expect(!tir.transmitted.transmitted);
}

test "equal-index grazing interfaces do not reflect" {
    const n = Vec3{ 0, 1, 0 };
    const grazing = unitVector(Vec3{ 1.0, -0.0001, 0 });

    const r = reflectance(@max(dot(neg(grazing), n), 0.0), 1.0);
    try std.testing.expectApproxEqAbs(0.0, r, 1e-12);

    const split = splitAtDielectric(grazing, n, 1.0);
    try std.testing.expectApproxEqAbs(0.0, split.reflectance, 1e-12);
    try std.testing.expectApproxEqAbs(1.0, split.transmittance, 1e-12);
    try std.testing.expect(split.transmitted.transmitted);
}

test "dielectric Fresnel weights stay bounded over an incidence sweep" {
    const n = Vec3{ 0, 1, 0 };

    for ([_]f64{ 1.0 / 1.5, 1.5, 1.0 / 2.4, 2.4 }) |ri| {
        for (0..128) |i| {
            const cosine = @as(f64, @floatFromInt(i)) / 127.0;
            const sine = @sqrt(@max(0.0, 1.0 - cosine * cosine));
            const incoming = unitVector(Vec3{ sine, -cosine, sine * 0.25 });
            const split = splitAtDielectric(incoming, n, ri);

            try std.testing.expect(split.reflectance >= 0.0);
            try std.testing.expect(split.reflectance <= 1.0);
            try std.testing.expect(split.transmittance >= 0.0);
            try std.testing.expect(split.transmittance <= 1.0);
            try std.testing.expectApproxEqAbs(1.0, split.reflectance + split.transmittance, 1e-12);

            const actual_cosine = @max(dot(neg(incoming), n), 0.0);
            const actual_sine = @sqrt(@max(0.0, 1.0 - actual_cosine * actual_cosine));
            if (ri * actual_sine > 1.0) {
                try std.testing.expectApproxEqAbs(1.0, split.reflectance, 1e-12);
                try std.testing.expectApproxEqAbs(0.0, split.transmittance, 1e-12);
            }
        }
    }
}

test "wider and dimmer studio panel specs preserve total emitted power" {
    const reach = 6.0;
    const center = Point3{ 0, 3, 0 };
    const model_box = AABB.init(
        Interval{ .min = -3.0, .max = 3.0 },
        Interval{ .min = 0.0, .max = 6.0 },
        Interval{ .min = -3.0, .max = 3.0 },
    );
    const base_options = StudioOptions{};
    const wide_options = StudioOptions{
        .panel_scale = 1.10,
        .emission = Color{ 6.5, 6.25, 6.0 },
    };

    const base = makeStudioPanelSpec(model_box, center, reach, base_options);
    const wide = makeStudioPanelSpec(model_box, center, reach, wide_options);

    try std.testing.expectApproxEqAbs(wide.area(), 4.0 * base.area(), 1e-12);
    inline for (0..3) |channel| {
        try std.testing.expectApproxEqAbs(wide.radiance[channel], base.radiance[channel] / 4.0, 1e-12);
    }

    const base_light = base.light();
    const wide_light = wide.light();
    try std.testing.expectApproxEqAbs(wide_light.area(), 4.0 * base_light.area(), 1e-12);
    inline for (0..3) |channel| {
        try std.testing.expectApproxEqAbs(wide_light.emission[channel], base_light.emission[channel] / 4.0, 1e-12);
    }
    try std.testing.expectApproxEqAbs(wide_light.power, base_light.power, 1e-12);
    try std.testing.expectEqual(base_light.intensity, wide_light.intensity);

    const base_material = base.material();
    const wide_material = wide.material();
    inline for (0..3) |channel| {
        try std.testing.expectApproxEqAbs(base_material.emission[channel], base.radiance[channel], 1e-12);
        try std.testing.expectApproxEqAbs(wide_material.emission[channel], wide.radiance[channel], 1e-12);
    }

    try std.testing.expectApproxEqAbs(wide_light.position[0], base_light.position[0], 1e-12);
    try std.testing.expectApproxEqAbs(wide_light.position[1], base_light.position[1], 1e-12);
    try std.testing.expectApproxEqAbs(wide_light.position[2], base_light.position[2], 1e-12);
}

test "an area light is sampled from its front face and through nothing solid" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(5);
    const rng = prng.random();

    // Facing down: edge_u x edge_v points along -y.
    const light = Light.quadLight(
        Point3{ -1, 3, -1 },
        Vec3{ 2, 0, 0 },
        Vec3{ 0, 0, 2 },
        Color{ 10, 10, 10 },
    );
    const albedo = Color{ 1, 1, 1 };

    var nothing = [_]Primitive{};
    const empty_world = try BVH.init(allocator, &nothing);
    defer empty_world.deinit();

    // Below it, facing up: lit.
    const lit = light.sampleDirect(empty_world, Point3{ 0, 0, 0 }, Vec3{ 0, 1, 0 }, albedo, rng);
    try std.testing.expect(lit[0] > 0.0);

    // Above it, facing down. The lamp's back is dark, and it is the near-zero
    // distance to a point just above the panel that makes this worth checking:
    // the geometry term divides by the square of it.
    const behind = light.sampleDirect(empty_world, Point3{ 0, 3.001, 0 }, Vec3{ 0, -1, 0 }, albedo, rng);
    try std.testing.expectEqual(Color{ 0, 0, 0 }, behind);

    // Facing away from the light entirely.
    const turned_away = light.sampleDirect(empty_world, Point3{ 0, 0, 0 }, Vec3{ 0, -1, 0 }, albedo, rng);
    try std.testing.expectEqual(Color{ 0, 0, 0 }, turned_away);

    // With something in the way.
    var blocker = [_]Primitive{
        Primitive{ .sphere = Sphere.init(Point3{ 0, 1.5, 0 }, 0.5, Material.lambertian(Color{ 0.5, 0.5, 0.5 })) },
    };
    const blocked_world = try BVH.init(allocator, &blocker);
    defer blocked_world.deinit();

    const blocked = light.sampleDirect(blocked_world, Point3{ 0, 0, 0 }, Vec3{ 0, 1, 0 }, albedo, rng);
    try std.testing.expectEqual(Color{ 0, 0, 0 }, blocked);
}

test "roulette never kills a path that has lost no energy" {
    const allocator = std.testing.allocator;

    // Two perfect mirrors facing each other, and a ray bouncing straight
    // between them. Metal with albedo 1 and no fuzz takes nothing from the
    // path, so its throughput stays exactly 1 however far it goes -- the same
    // condition a ray inside glass is in, arranged so it cannot end early.
    var scene = SceneData.init(allocator, CameraSpec{
        .lookfrom = Point3{ 0, 1, 0 },
        .lookat = Point3{ 0, 0, 0 },
        .vfov = 40.0,
    });
    defer scene.deinit();

    const mirror = Material.metal(Color{ 1, 1, 1 }, 0.0);
    try scene.addQuad(Point3{ -2, 0, -2 }, Vec3{ 4, 0, 0 }, Vec3{ 0, 0, 4 }, mirror);
    try scene.addQuad(Point3{ -2, 2, -2 }, Vec3{ 4, 0, 0 }, Vec3{ 0, 0, 4 }, mirror);

    const world = try BVH.init(allocator, scene.primitives.items);
    defer world.deinit();

    const ctx = RenderContext{
        .world = world,
        .background = .{ .solid = Color{ 0, 0, 0 } },
        .max_depth = 20,
    };

    var prng = std.Random.DefaultPrng.init(3);
    const rng = prng.random();

    // Well past `roulette_min_bounces`, so roulette gets many chances to fire.
    for (0..64) |_| {
        var stats = PathStats{};
        _ = rayColorInner(ctx, Ray.init(Point3{ 0, 1, 0 }, Vec3{ 0, -1, 0 }), ctx.max_depth, rng, true, Color{ 1, 1, 1 }, &stats);

        // Capping survival at 0.95 used to end roughly half of these, and on a
        // specular surface an ended path brings back nothing at all.
        try std.testing.expect(!stats.roulette_killed);
        try std.testing.expect(stats.exhausted);
        try std.testing.expectEqual(@as(u32, 20), stats.bounces);
    }
}

test "nested dielectric Russian roulette conserves aggregate branch weight" {
    const allocator = std.testing.allocator;

    // Two concentric dielectric shells force nested Fresnel lobes on the
    // same camera ray.  A single direct route crosses the outer/inner surfaces
    // several times, and reflected lobes create still deeper branch trees.
    // With a solid white background and no diffuse/emissive contribution, the
    // aggregate of all branches must remain one unit of radiance in the mean;
    // losing an outer or inner Fresnel weight, or compensation by the wrong
    // survival probability, shifts that mean materially.
    var scene = SceneData.init(allocator, CameraSpec{
        .lookfrom = Point3{ 0, 0, -4 },
        .lookat = Point3{ 0, 0, 0 },
        .vfov = 40.0,
    });
    defer scene.deinit();

    try scene.addSphere(Sphere.init(Point3{ 0, 0, 0 }, 2.0, Material.dielectric(1.5)));
    try scene.addSphere(Sphere.init(Point3{ 0, 0, 0 }, 1.0, Material.dielectric(2.4)));

    const world = try BVH.init(allocator, scene.primitives.items);
    defer world.deinit();

    const ctx = RenderContext{
        .world = world,
        .background = .{ .solid = Color{ 1, 1, 1 } },
        .max_depth = 12,
    };

    var prng = std.Random.DefaultPrng.init(22);
    const rng = prng.random();
    var aggregate: f64 = 0.0;
    var roulette_kills: u32 = 0;
    const trials: u32 = 512;

    for (0..trials) |_| {
        var stats = PathStats{};
        const radiance = rayColorInner(
            ctx,
            Ray.init(Point3{ 0, 0, -4 }, Vec3{ 0, 0, 1 }),
            ctx.max_depth,
            rng,
            true,
            Color{ 1, 1, 1 },
            &stats,
        );
        aggregate += radiance[0];
        if (stats.roulette_killed) roulette_kills += 1;
    }

    const mean = aggregate / @as(f64, @floatFromInt(trials));
    try std.testing.expect(roulette_kills > 0);
    try std.testing.expectApproxEqRel(1.0, mean, 0.08);
}

test "roulette still ends a path once the path has gone dim" {
    const allocator = std.testing.allocator;

    // A ray shut inside a very dark diffuse sphere. Every bounce keeps a fifth
    // of the light, so the throughput collapses and roulette should step in --
    // which is the whole point of it, and must survive the change above.
    var scene = SceneData.init(allocator, CameraSpec{
        .lookfrom = Point3{ 0, 0, 0 },
        .lookat = Point3{ 0, 0, -1 },
        .vfov = 40.0,
    });
    defer scene.deinit();

    try scene.addSphere(Sphere.init(Point3{ 0, 0, 0 }, 50.0, Material.lambertian(Color{ 0.2, 0.2, 0.2 })));

    const world = try BVH.init(allocator, scene.primitives.items);
    defer world.deinit();

    const ctx = RenderContext{
        .world = world,
        .background = .{ .solid = Color{ 0, 0, 0 } },
        .max_depth = 40,
    };

    var prng = std.Random.DefaultPrng.init(4);
    const rng = prng.random();

    var killed: u32 = 0;
    const trials = 64;
    for (0..trials) |_| {
        var stats = PathStats{};
        _ = rayColorInner(ctx, Ray.init(Point3{ 0, 0, 0 }, Vec3{ 0, 0, -1 }), ctx.max_depth, rng, true, Color{ 1, 1, 1 }, &stats);
        if (stats.roulette_killed) killed += 1;
    }

    // Throughput is 0.2^4 by the time roulette is allowed to fire, so in
    // practice it ends every one of them; requiring most is enough to show it
    // still works without pinning the test to the exact albedo.
    try std.testing.expect(killed > trials / 2);
}

test "emission stops being counted once a path has touched a diffuse surface" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(9);
    const rng = prng.random();

    // A mirror on the floor with a lamp above it, so a ray aimed straight down
    // reflects straight back up into the light. Metal with no fuzz makes the
    // whole path deterministic.
    var scene = SceneData.init(allocator, CameraSpec{
        .lookfrom = Point3{ 0, 1, 0 },
        .lookat = Point3{ 0, 0, 0 },
        .vfov = 40.0,
    });
    defer scene.deinit();

    try scene.addQuad(
        Point3{ -2, 0, -2 },
        Vec3{ 4, 0, 0 },
        Vec3{ 0, 0, 4 },
        Material.metal(Color{ 1, 1, 1 }, 0.0),
    );
    try scene.addQuad(
        Point3{ -2, 3, -2 },
        Vec3{ 4, 0, 0 },
        Vec3{ 0, 0, 4 },
        Material.diffuseLight(Color{ 1, 1, 1 }, 6.0),
    );

    const world = try BVH.init(allocator, scene.primitives.items);
    defer world.deinit();

    var map = try PhotonMap.init(allocator, 1, Point3{ -4, -1, -4 }, Point3{ 4, 4, 4 }, 4);
    defer map.deinit();

    const down = Ray.init(Point3{ 0, 1, 0 }, Vec3{ 0, -1, 0 });
    const with_map = RenderContext{
        .world = world,
        .background = .{ .solid = Color{ 0, 0, 0 } },
        .photon_map = &map,
        // Matches the depth passed below, so the roulette sees a path two
        // bounces old rather than one that has been going for forty.
        .max_depth = 8,
    };

    // Straight from the camera: the lamp's reflection is visible, and nothing
    // else accounts for it.
    const seen = rayColorInner(with_map, down, 8, rng, true, Color{ 1, 1, 1 }, null);
    try std.testing.expectApproxEqAbs(6.0, seen[0], 1e-9);

    // The same path, but reached after a diffuse bounce. Direct sampling
    // covered the lamp at that surface and the caustic map covers it arriving
    // via the mirror, so counting it here would be the third time.
    const already_accounted = rayColorInner(with_map, down, 8, rng, false, Color{ 1, 1, 1 }, null);
    try std.testing.expectEqual(Color{ 0, 0, 0 }, already_accounted);

    // Without a caustic map nothing else covers specular paths, so the
    // renderer falls back to counting them: plain path tracing.
    const path_traced = RenderContext{
        .world = world,
        .background = .{ .solid = Color{ 0, 0, 0 } },
        .photon_map = null,
        .max_depth = 8,
    };
    const counted = rayColorInner(path_traced, down, 8, rng, false, Color{ 1, 1, 1 }, null);
    try std.testing.expectApproxEqAbs(6.0, counted[0], 1e-9);
}

test "the photon grid ignores the ground sphere it stands on" {
    const ground = Primitive{ .sphere = Sphere.init(Point3{ 0, -1000, 0 }, 1000, Material.lambertian(Color{ 0.5, 0.5, 0.5 })) };
    const glass = Primitive{ .sphere = Sphere.init(Point3{ 0, 1, 0 }, 1.0, Material.dielectric(1.5)) };

    var open_scene = [_]Primitive{ ground, glass };
    const open_box = AABB.fromBoxes(ground.boundingBox(), glass.boundingBox());
    const open = derivePhotonBounds(&open_scene, open_box);

    // The scene is 2000 units across. Covering it would put every cell about
    // 15 units wide against a gather radius of 0.2.
    inline for (0..3) |axis| {
        try std.testing.expect(open.max[axis] - open.min[axis] <= min_photon_extent + 1e-9);
    }

    // The glass has to be inside it, or its caustic never lands anywhere.
    try std.testing.expect(open.min[1] <= 0.0 and open.max[1] >= 2.0);
    try std.testing.expect(open.min[0] <= -1.0 and open.max[0] >= 1.0);

    // A scene small enough to cover entirely should be covered entirely, walls
    // and all: caustics in a closed room land well above the floor.
    var room = [_]Primitive{
        Primitive{ .sphere = Sphere.init(Point3{ 0, 1, 0 }, 1.0, Material.dielectric(1.5)) },
        Primitive{ .triangle = Triangle.init(Point3{ -3, 0, -3 }, Point3{ 3, 0, -3 }, Point3{ 3, 6, -3 }, Material.lambertian(Color{ 0.7, 0.7, 0.7 })) },
    };
    var room_box = AABB.empty;
    for (room) |prim| room_box = AABB.fromBoxes(room_box, prim.boundingBox());

    const closed = derivePhotonBounds(&room, room_box);
    inline for (0..3) |axis| {
        try std.testing.expectApproxEqAbs(room_box.axis(axis).min, closed.min[axis], 1e-9);
        try std.testing.expectApproxEqAbs(room_box.axis(axis).max, closed.max[axis], 1e-9);
    }
}

test "a fitted mesh lands where it was asked to" {
    const allocator = std.testing.allocator;

    const triangles = try allocator.alloc(Triangle, 1);
    triangles[0] = Triangle.init(
        Point3{ 100, 50, 20 },
        Point3{ 110, 50, 20 },
        Point3{ 100, 54, 20 },
        Material.lambertian(Color{ 0.5, 0.5, 0.5 }),
    );
    var mesh = Mesh{ .triangles = triangles, .allocator = allocator };
    defer mesh.deinit();

    // Longest side is 10, so fitting it to 5 halves the mesh.
    mesh.fitTo(Point3{ 1, 2, 3 }, 5.0);

    var box = mesh.bounds();
    try std.testing.expectApproxEqAbs(5.0, box.x.size(), 1e-9);
    try std.testing.expectApproxEqAbs(2.0, box.y.size(), 1e-9);
    try std.testing.expectApproxEqAbs(1.0, (box.x.min + box.x.max) / 2.0, 1e-9);
    try std.testing.expectApproxEqAbs(2.0, (box.y.min + box.y.max) / 2.0, 1e-9);
    try std.testing.expectApproxEqAbs(3.0, (box.z.min + box.z.max) / 2.0, 1e-9);

    mesh.placeOnGround(0.0);
    box = mesh.bounds();
    try std.testing.expectApproxEqAbs(0.0, box.y.min, 1e-9);
    try std.testing.expectApproxEqAbs(2.0, box.y.max, 1e-9);

    // Sitting it on the floor must not have resized or slid it sideways.
    try std.testing.expectApproxEqAbs(5.0, box.x.size(), 1e-9);
    try std.testing.expectApproxEqAbs(1.0, (box.x.min + box.x.max) / 2.0, 1e-9);
}

// ============================================================================
// Tests - OBJ Parsing
// ============================================================================

test "obj faces carry positions, and indices come back zero-based" {
    const source =
        \\# a comment, and the blank line below is not an error
        \\
        \\v 1.0 2.0 3.0
        \\v 4.0 5.0 6.0
        \\v 7.0 8.0 9.0
        \\f 1 2 3
    ;

    const data = try parseOBJText(std.testing.allocator, source);
    defer data.deinit();

    try std.testing.expectEqual(@as(usize, 3), data.vertices.len);
    try std.testing.expectEqual(Vec3{ 1.0, 2.0, 3.0 }, data.vertices[0]);
    try std.testing.expectEqual(Vec3{ 7.0, 8.0, 9.0 }, data.vertices[2]);

    try std.testing.expectEqual(@as(usize, 1), data.faces.len);

    // OBJ counts from 1 and we count from 0. An off-by-one here would still
    // render, just as the wrong triangle.
    try std.testing.expectEqual(@as(u32, 0), data.faces[0].v0);
    try std.testing.expectEqual(@as(u32, 1), data.faces[0].v1);
    try std.testing.expectEqual(@as(u32, 2), data.faces[0].v2);
    try std.testing.expect(!data.faces[0].hasNormals());
}

test "obj face formats all resolve to the same triangle" {
    // v, v/vt, v//vn and v/vt/vn. Spot is the v/vt one; the teapot and the
    // dragon are plain v; models with normals use the other two.
    const cases = [_][]const u8{
        \\v 0 0 0
        \\v 1 0 0
        \\v 0 1 0
        \\vn 0 0 1
        \\f 1 2 3
        ,
        \\v 0 0 0
        \\v 1 0 0
        \\v 0 1 0
        \\vn 0 0 1
        \\vt 0.5 0.5
        \\f 1/1 2/1 3/1
        ,
        \\v 0 0 0
        \\v 1 0 0
        \\v 0 1 0
        \\vn 0 0 1
        \\f 1//1 2//1 3//1
        ,
        \\v 0 0 0
        \\v 1 0 0
        \\v 0 1 0
        \\vn 0 0 1
        \\vt 0.5 0.5
        \\f 1/1/1 2/1/1 3/1/1
        ,
    };
    // Only the last two name a normal.
    const expect_normals = [_]bool{ false, false, true, true };

    for (cases, expect_normals) |source, wants_normals| {
        const data = try parseOBJText(std.testing.allocator, source);
        defer data.deinit();

        try std.testing.expectEqual(@as(usize, 3), data.vertices.len);
        try std.testing.expectEqual(@as(usize, 1), data.normals.len);
        try std.testing.expectEqual(@as(usize, 1), data.faces.len);

        const face = data.faces[0];
        try std.testing.expectEqual(@as(u32, 0), face.v0);
        try std.testing.expectEqual(@as(u32, 1), face.v1);
        try std.testing.expectEqual(@as(u32, 2), face.v2);

        try std.testing.expectEqual(wants_normals, face.hasNormals());
        if (wants_normals) {
            try std.testing.expectEqual(@as(u32, 0), face.n0);
            try std.testing.expectEqual(@as(u32, 0), face.n2);
        }
    }
}

test "obj polygons are fanned into triangles from the first vertex" {
    const source =
        \\v 0 0 0
        \\v 1 0 0
        \\v 2 0 0
        \\v 3 0 0
        \\v 4 0 0
        \\f 1 2 3 4 5
    ;

    const data = try parseOBJText(std.testing.allocator, source);
    defer data.deinit();

    // A fan over n vertices is n - 2 triangles, every one of them hinged on the
    // first: (0,1,2), (0,2,3), (0,3,4).
    try std.testing.expectEqual(@as(usize, 3), data.faces.len);
    for (data.faces, 0..) |face, i| {
        try std.testing.expectEqual(@as(u32, 0), face.v0);
        try std.testing.expectEqual(@as(u32, @intCast(i + 1)), face.v1);
        try std.testing.expectEqual(@as(u32, @intCast(i + 2)), face.v2);
    }
}

test "obj lines the parser does not handle are skipped, not misread" {
    const source =
        "mtllib scene.mtl\r\n" ++
        "o some_object\r\n" ++
        "g some_group\r\n" ++
        "usemtl red\r\n" ++
        "s off\r\n" ++
        "vt 0.25 0.75\r\n" ++
        "v 1 2 3\r\n" ++
        "v 4 5 6\r\n" ++
        "v 7 8 9\r\n" ++
        "vn 0 1 0\r\n" ++
        "f 1 2 3\r\n";

    const data = try parseOBJText(std.testing.allocator, source);
    defer data.deinit();

    // vt must not be mistaken for a vertex, and CRLF must not leave a stray
    // carriage return inside the last number on every line.
    try std.testing.expectEqual(@as(usize, 3), data.vertices.len);
    try std.testing.expectEqual(Vec3{ 7, 8, 9 }, data.vertices[2]);
    try std.testing.expectEqual(@as(usize, 1), data.normals.len);
    try std.testing.expectEqual(Vec3{ 0, 1, 0 }, data.normals[0]);
    try std.testing.expectEqual(@as(usize, 1), data.faces.len);
}

test "obj vertices may carry a fourth component, which is ignored" {
    const source =
        \\v 1 2 3 1.0
        \\v 4 5 6 0.5
        \\v 7 8 9 1.0
        \\f 1 2 3
    ;

    const data = try parseOBJText(std.testing.allocator, source);
    defer data.deinit();

    try std.testing.expectEqual(@as(usize, 3), data.vertices.len);
    try std.testing.expectEqual(Vec3{ 4, 5, 6 }, data.vertices[1]);
}

test "obj input the parser cannot honour is rejected rather than guessed at" {
    const allocator = std.testing.allocator;

    // Index 0 does not exist in a format that counts from 1.
    try std.testing.expectError(error.InvalidIndex, parseOBJText(allocator,
        \\v 0 0 0
        \\f 0 0 0
    ));

    // A negative index that reaches back past the first vertex.
    try std.testing.expectError(error.InvalidIndex, parseOBJText(allocator,
        \\v 0 0 0
        \\v 1 0 0
        \\f -1 -2 -3
    ));

    // A face needs three corners.
    try std.testing.expectError(error.InvalidFormat, parseOBJText(allocator,
        \\v 0 0 0
        \\v 1 0 0
        \\f 1 2
    ));

    // A position needs three components.
    try std.testing.expectError(error.InvalidFormat, parseOBJText(allocator,
        \\v 1 2
    ));

    // And a number has to be one.
    try std.testing.expectError(error.InvalidCharacter, parseOBJText(allocator,
        \\v 1 2 three
    ));
}

test "obj negative indices count back from the vertices seen so far" {
    const allocator = std.testing.allocator;

    {
        // -1 is the most recent vertex, -3 the one two before it.
        const data = try parseOBJText(allocator,
            \\v 0 0 0
            \\v 1 0 0
            \\v 0 1 0
            \\f -3 -2 -1
        );
        defer data.deinit();

        try std.testing.expectEqual(@as(usize, 1), data.faces.len);
        try std.testing.expectEqual(@as(u32, 0), data.faces[0].v0);
        try std.testing.expectEqual(@as(u32, 1), data.faces[0].v1);
        try std.testing.expectEqual(@as(u32, 2), data.faces[0].v2);
    }

    {
        // "So far" is the point in the file, not the end of it: the same face
        // line means different vertices after more have been defined. This is
        // the whole reason the count is threaded through the parser.
        const data = try parseOBJText(allocator,
            \\v 0 0 0
            \\v 1 0 0
            \\v 0 1 0
            \\f -3 -2 -1
            \\v 10 0 0
            \\v 11 0 0
            \\v 10 1 0
            \\f -3 -2 -1
        );
        defer data.deinit();

        try std.testing.expectEqual(@as(usize, 2), data.faces.len);
        try std.testing.expectEqual(@as(u32, 0), data.faces[0].v0);
        try std.testing.expectEqual(@as(u32, 3), data.faces[1].v0);
        try std.testing.expectEqual(@as(u32, 5), data.faces[1].v2);
    }

    {
        // Mixed with absolute indices, and negative normals resolving against
        // their own count rather than the vertex one.
        const data = try parseOBJText(allocator,
            \\v 0 0 0
            \\v 1 0 0
            \\v 0 1 0
            \\vn 0 0 1
            \\vn 0 1 0
            \\f 1//-2 -2//-1 -1//1
        );
        defer data.deinit();

        const face = data.faces[0];
        try std.testing.expectEqual(@as(u32, 0), face.v0);
        try std.testing.expectEqual(@as(u32, 1), face.v1);
        try std.testing.expectEqual(@as(u32, 2), face.v2);
        try std.testing.expectEqual(@as(u32, 0), face.n0);
        try std.testing.expectEqual(@as(u32, 1), face.n1);
        try std.testing.expectEqual(@as(u32, 0), face.n2);
    }
}

test "an obj with no faces yields an empty mesh rather than an error" {
    // A point cloud is not something to render, but it is not malformed, and
    // the loader should not fall over on it.
    const data = try parseOBJText(std.testing.allocator,
        \\v 0 0 0
        \\v 1 0 0
    );
    defer data.deinit();

    try std.testing.expectEqual(@as(usize, 2), data.vertices.len);
    try std.testing.expectEqual(@as(usize, 0), data.faces.len);
}
// ============================================================================
// Tests - BVH Construction
// ============================================================================

test "selectNth puts the median in place and everything smaller before it" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(17);
    const rng = prng.random();

    const material = Material.lambertian(Color{ 0.5, 0.5, 0.5 });

    // Ordered, reversed, shuffled, and all-equal. The last is the one that
    // makes a Hoare partition loop forever if the scan bounds are wrong, and
    // it is not exotic: a wall of coplanar triangles has one centroid.
    const layouts = [_][]const u8{ "ordered", "reversed", "shuffled", "equal" };

    for (layouts) |layout| {
        for ([_]usize{ 1, 2, 3, 8, 33, 64 }) |count| {
            const primitives = try allocator.alloc(Primitive, count);
            defer allocator.free(primitives);

            for (primitives, 0..) |*primitive, i| {
                const x: f64 = if (std.mem.eql(u8, layout, "equal"))
                    1.0
                else if (std.mem.eql(u8, layout, "reversed"))
                    @floatFromInt(count - i)
                else
                    @floatFromInt(i);
                primitive.* = Primitive{ .sphere = Sphere.init(Point3{ x, 0, 0 }, 0.1, material) };
            }

            if (std.mem.eql(u8, layout, "shuffled")) rng.shuffle(Primitive, primitives);

            const n = count / 2;
            selectNth(primitives, n, 0);

            const pivot = primitiveCentroid(primitives[n], 0);
            for (primitives[0..n]) |before| {
                try std.testing.expect(primitiveCentroid(before, 0) <= pivot);
            }
            for (primitives[n + 1 ..]) |after| {
                try std.testing.expect(primitiveCentroid(after, 0) >= pivot);
            }
        }
    }
}

test "selectNth keeps every primitive it was given" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(23);
    const rng = prng.random();

    const material = Material.lambertian(Color{ 0.5, 0.5, 0.5 });
    const count = 128;

    const primitives = try allocator.alloc(Primitive, count);
    defer allocator.free(primitives);
    for (primitives, 0..) |*primitive, i| {
        primitive.* = Primitive{ .sphere = Sphere.init(Point3{ @floatFromInt(i), 0, 0 }, 0.1, material) };
    }
    rng.shuffle(Primitive, primitives);

    selectNth(primitives, count / 2, 0);

    // Partitioning may reorder, but losing or duplicating a primitive would
    // drop geometry out of the scene, which the render would show as a hole.
    var seen = [_]bool{false} ** count;
    for (primitives) |primitive| {
        const i: usize = @intFromFloat(primitive.sphere.center[0]);
        try std.testing.expect(!seen[i]);
        seen[i] = true;
    }
    for (seen) |s| try std.testing.expect(s);
}

test "mtl parser collects supported material properties and skips textures" {
    const data = try parseMTLText(std.testing.allocator,
        \\# texture maps are for a renderer with UV sampling
        \\newmtl paint
        \\Kd 0.1 0.2 0.3
        \\map_Kd paint.png
        \\newmtl chrome
        \\Ks 0.8 0.7 0.6
        \\Ns 250
        \\illum 3
        \\newmtl water
        \\Ni 1.33
        \\Tr 0.75
    );
    defer data.deinit();

    try std.testing.expectEqual(@as(usize, 3), data.materials.len);
    try std.testing.expectEqualStrings("paint", data.materials[0].name);
    try std.testing.expectEqual(Color{ 0.1, 0.2, 0.3 }, data.materials[0].kd);
    try std.testing.expectEqualStrings("chrome", data.materials[1].name);
    try std.testing.expectEqual(Color{ 0.8, 0.7, 0.6 }, data.materials[1].ks);
    try std.testing.expectApproxEqAbs(250.0, data.materials[1].ns, 1e-9);
    try std.testing.expectEqual(@as(u32, 3), data.materials[1].illum);
    try std.testing.expectEqualStrings("water", data.materials[2].name);
    try std.testing.expectApproxEqAbs(1.33, data.materials[2].ni, 1e-9);
    try std.testing.expectApproxEqAbs(0.25, data.materials[2].opacity, 1e-9);
}

test "mtl entries map to diffuse specular and transparent renderer materials" {
    const data = try parseMTLText(std.testing.allocator,
        \\newmtl matte
        \\Kd 0.2 0.4 0.6
        \\newmtl mirror
        \\Ks 0.9 0.8 0.7
        \\Ns 500
        \\illum 3
        \\newmtl glass
        \\Kd 0.1 0.9 0.4
        \\Ni 1.33
        \\d 0.4
    );
    defer data.deinit();

    const diffuse = materialFromMTL(data.materials[0]);
    try std.testing.expectEqual(MaterialType.lambertian, diffuse.material_type);
    try std.testing.expectEqual(Color{ 0.2, 0.4, 0.6 }, diffuse.albedo);

    const specular = materialFromMTL(data.materials[1]);
    try std.testing.expectEqual(MaterialType.metal, specular.material_type);
    try std.testing.expectEqual(Color{ 0.9, 0.8, 0.7 }, specular.albedo);
    try std.testing.expect(specular.fuzz < 0.1);

    const transparent = materialFromMTL(data.materials[2]);
    try std.testing.expectEqual(MaterialType.dielectric, transparent.material_type);
    try std.testing.expectApproxEqAbs(1.33, transparent.refraction_index, 1e-9);
}

test "obj usemtl records the active material for each face" {
    const data = try parseOBJText(std.testing.allocator,
        \\mtllib scene.mtl
        \\v 0 0 0
        \\v 1 0 0
        \\v 0 1 0
        \\v 0 0 1
        \\f 1 2 3
        \\usemtl red
        \\f 1 2 4
        \\usemtl blue
        \\f 1 3 4
        \\usemtl missing
        \\f 2 3 4
    );
    defer data.deinit();

    try std.testing.expectEqual(@as(usize, 1), data.mtllibs.len);
    try std.testing.expectEqualStrings("scene.mtl", data.mtllibs[0]);
    try std.testing.expectEqual(@as(usize, 4), data.faces.len);
    try std.testing.expectEqual(@as(?[]const u8, null), data.faces[0].material_name);
    try std.testing.expectEqualStrings("red", data.faces[1].material_name.?);
    try std.testing.expectEqualStrings("blue", data.faces[2].material_name.?);
    try std.testing.expectEqualStrings("missing", data.faces[3].material_name.?);
}

test "mesh construction uses face materials and falls back to the default" {
    const obj_data = try parseOBJText(std.testing.allocator,
        \\v 0 0 0
        \\v 1 0 0
        \\v 0 1 0
        \\v 0 0 1
        \\f 1 2 3
        \\usemtl red
        \\f 1 2 4
        \\usemtl blue
        \\f 1 3 4
        \\usemtl missing
        \\f 2 3 4
    );
    defer obj_data.deinit();

    const mtl_data = try parseMTLText(std.testing.allocator,
        \\newmtl red
        \\Kd 0.8 0.1 0.1
        \\newmtl blue
        \\Ks 0.1 0.2 0.9
        \\Ns 200
        \\illum 3
    );
    defer mtl_data.deinit();

    var materials = std.StringHashMap(Material).init(std.testing.allocator);
    defer materials.deinit();
    for (mtl_data.materials) |entry| {
        try materials.put(entry.name, materialFromMTL(entry));
    }

    const default_material = Material.lambertian(Color{ 0.5, 0.5, 0.5 });
    var mesh = try buildMeshFromOBJData(std.testing.allocator, obj_data, default_material, &materials, "OBJ");
    defer mesh.deinit();

    try std.testing.expectEqual(@as(usize, 4), mesh.triangles.len);
    try std.testing.expectEqual(default_material.albedo, mesh.triangles[0].material.albedo);
    try std.testing.expectEqual(MaterialType.lambertian, mesh.triangles[1].material.material_type);
    try std.testing.expectEqual(Color{ 0.8, 0.1, 0.1 }, mesh.triangles[1].material.albedo);
    try std.testing.expectEqual(MaterialType.metal, mesh.triangles[2].material.material_type);
    try std.testing.expectEqual(Color{ 0.1, 0.2, 0.9 }, mesh.triangles[2].material.albedo);
    try std.testing.expectEqual(default_material.albedo, mesh.triangles[3].material.albedo);

    var single_material_mesh = try buildMeshFromOBJData(std.testing.allocator, obj_data, default_material, null, "OBJ");
    defer single_material_mesh.deinit();
    for (single_material_mesh.triangles) |triangle| {
        try std.testing.expectEqual(default_material.albedo, triangle.material.albedo);
    }
}

test "mtllib paths are resolved beside the obj file" {
    const relative = try pathRelativeToObj(std.testing.allocator, "models/creature/model.obj", "materials/body.mtl");
    defer std.testing.allocator.free(relative);
    try std.testing.expectEqualStrings("models/creature/materials/body.mtl", relative);

    const basename = try pathRelativeToObj(std.testing.allocator, "model.obj", "body.mtl");
    defer std.testing.allocator.free(basename);
    try std.testing.expectEqualStrings("body.mtl", basename);
}

// ============================================================================
// Tests - PLY Parsing
// ============================================================================

fn expectSameMeshData(a: OBJData, b: OBJData) !void {
    try std.testing.expectEqual(a.vertices.len, b.vertices.len);
    try std.testing.expectEqual(a.normals.len, b.normals.len);
    try std.testing.expectEqual(a.faces.len, b.faces.len);
    for (a.vertices, b.vertices) |av, bv| try std.testing.expectEqual(av, bv);
    for (a.normals, b.normals) |an, bn| try std.testing.expectEqual(an, bn);
    for (a.faces, b.faces) |af, bf| try std.testing.expectEqual(af, bf);
}

test "ply ascii triangles parse and ignore extra vertex properties" {
    const source =
        \\ply
        \\format ascii 1.0
        \\comment confidence is present in Stanford scans but is not geometry
        \\element vertex 4
        \\property float x
        \\property float y
        \\property float z
        \\property uchar confidence
        \\property float intensity
        \\element face 2
        \\property list uchar int vertex_indices
        \\end_header
        \\0 0 0 255 0.25
        \\1 0 0 254 0.50
        \\1 1 0 253 0.75
        \\0 1 0 252 1.00
        \\3 0 1 2
        \\3 0 2 3
    ;
    const data = try parsePLYText(std.testing.allocator, source);
    defer data.deinit();
    try std.testing.expectEqual(@as(usize, 4), data.vertices.len);
    try std.testing.expectEqual(Vec3{ 1, 1, 0 }, data.vertices[2]);
    try std.testing.expectEqual(@as(usize, 0), data.normals.len);
    try std.testing.expectEqual(@as(usize, 2), data.faces.len);
    try std.testing.expectEqual(Face{ .v0 = 0, .v1 = 1, .v2 = 2, .n0 = 0xFFFFFFFF, .n1 = 0xFFFFFFFF, .n2 = 0xFFFFFFFF, .material_name = null }, data.faces[0]);
    try std.testing.expectEqual(Face{ .v0 = 0, .v1 = 2, .v2 = 3, .n0 = 0xFFFFFFFF, .n1 = 0xFFFFFFFF, .n2 = 0xFFFFFFFF, .material_name = null }, data.faces[1]);
}

test "ply binary little endian matches ascii and skips extra vertex properties" {
    const ascii_source =
        \\ply
        \\format ascii 1.0
        \\element vertex 4
        \\property float x
        \\property float y
        \\property float z
        \\property uchar confidence
        \\element face 2
        \\property list uchar int vertex_indices
        \\end_header
        \\0 0 0 7
        \\1 0 0 8
        \\1 1 0 9
        \\0 1 0 10
        \\3 0 1 2
        \\3 0 2 3
    ;
    const binary_source =
        "ply\n" ++ "format binary_little_endian 1.0\n" ++ "element vertex 4\n" ++
        "property float x\n" ++ "property float y\n" ++ "property float z\n" ++ "property uchar confidence\n" ++
        "element face 2\n" ++ "property list uchar int vertex_indices\n" ++ "end_header\n" ++
        "\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x07" ++
        "\x00\x00\x80\x3f\x00\x00\x00\x00\x00\x00\x00\x00\x08" ++
        "\x00\x00\x80\x3f\x00\x00\x80\x3f\x00\x00\x00\x00\x09" ++
        "\x00\x00\x00\x00\x00\x00\x80\x3f\x00\x00\x00\x00\x0a" ++
        "\x03\x00\x00\x00\x00\x01\x00\x00\x00\x02\x00\x00\x00" ++
        "\x03\x00\x00\x00\x00\x02\x00\x00\x00\x03\x00\x00\x00";
    const ascii_data = try parsePLYText(std.testing.allocator, ascii_source);
    defer ascii_data.deinit();
    const binary_data = try parsePLYText(std.testing.allocator, binary_source);
    defer binary_data.deinit();
    try expectSameMeshData(ascii_data, binary_data);
}

test "ply binary skips properties of every width, before and after the coordinates" {
    // The 1-byte case alone does not exercise the width table: getting short
    // or double wrong slides every later read by a few bytes and quietly
    // produces a different mesh. Real scans carry exactly this mix -- Stanford
    // files ship confidence and intensity floats alongside uchar colours.
    const ascii_source =
        \\ply
        \\format ascii 1.0
        \\element vertex 3
        \\property ushort id
        \\property float x
        \\property float y
        \\property float z
        \\property double weight
        \\property uchar flag
        \\element face 1
        \\property list uchar int vertex_indices
        \\end_header
        \\258 0 0 0 1.0 7
        \\259 1 0 0 1.0 8
        \\260 1 1 0 1.0 9
        \\3 0 1 2
    ;

    const one: []const u8 = "\x00\x00\x80\x3f"; // 1.0 as float32, little endian
    const zero: []const u8 = "\x00\x00\x00\x00";
    const weight: []const u8 = "\x00\x00\x00\x00\x00\x00\xf0\x3f"; // 1.0 as float64

    const binary_source =
        "ply\n" ++ "format binary_little_endian 1.0\n" ++ "element vertex 3\n" ++
        "property ushort id\n" ++
        "property float x\n" ++ "property float y\n" ++ "property float z\n" ++
        "property double weight\n" ++ "property uchar flag\n" ++
        "element face 1\n" ++ "property list uchar int vertex_indices\n" ++ "end_header\n" ++
        "\x02\x01" ++ zero ++ zero ++ zero ++ weight ++ "\x07" ++
        "\x03\x01" ++ one ++ zero ++ zero ++ weight ++ "\x08" ++
        "\x04\x01" ++ one ++ one ++ zero ++ weight ++ "\x09" ++
        "\x03\x00\x00\x00\x00\x01\x00\x00\x00\x02\x00\x00\x00";

    const ascii_data = try parsePLYText(std.testing.allocator, ascii_source);
    defer ascii_data.deinit();
    const binary_data = try parsePLYText(std.testing.allocator, binary_source);
    defer binary_data.deinit();

    try std.testing.expectEqual(@as(usize, 3), binary_data.vertices.len);
    try std.testing.expectEqual(Vec3{ 1, 1, 0 }, binary_data.vertices[2]);
    try expectSameMeshData(ascii_data, binary_data);
}

test "ply nx ny nz properties become per-vertex normals" {
    const source =
        \\ply
        \\format ascii 1.0
        \\element vertex 3
        \\property float x
        \\property float y
        \\property float z
        \\property float nx
        \\property float ny
        \\property float nz
        \\property uchar red
        \\property uchar green
        \\property uchar blue
        \\element face 1
        \\property list uchar uint vertex_indices
        \\end_header
        \\0 0 0 0 0 1 255 0 0
        \\1 0 0 0 1 0 0 255 0
        \\0 1 0 1 0 0 0 0 255
        \\3 0 1 2
    ;
    const data = try parsePLYText(std.testing.allocator, source);
    defer data.deinit();
    try std.testing.expectEqual(@as(usize, 3), data.normals.len);
    try std.testing.expectEqual(Vec3{ 0, 0, 1 }, data.normals[0]);
    try std.testing.expectEqual(Vec3{ 0, 1, 0 }, data.normals[1]);
    try std.testing.expectEqual(Vec3{ 1, 0, 0 }, data.normals[2]);
    try std.testing.expect(data.faces[0].hasNormals());
    try std.testing.expectEqual(@as(u32, 0), data.faces[0].n0);
    try std.testing.expectEqual(@as(u32, 2), data.faces[0].n2);
}

test "ply polygon faces are fanned into triangles from the first vertex" {
    const source =
        \\ply
        \\format ascii 1.0
        \\element vertex 4
        \\property float x
        \\property float y
        \\property float z
        \\element face 1
        \\property list uchar int vertex_indices
        \\end_header
        \\0 0 0
        \\1 0 0
        \\1 1 0
        \\0 1 0
        \\4 0 1 2 3
    ;
    const data = try parsePLYText(std.testing.allocator, source);
    defer data.deinit();
    try std.testing.expectEqual(@as(usize, 2), data.faces.len);
    try std.testing.expectEqual(Face{ .v0 = 0, .v1 = 1, .v2 = 2, .n0 = 0xFFFFFFFF, .n1 = 0xFFFFFFFF, .n2 = 0xFFFFFFFF, .material_name = null }, data.faces[0]);
    try std.testing.expectEqual(Face{ .v0 = 0, .v1 = 2, .v2 = 3, .n0 = 0xFFFFFFFF, .n1 = 0xFFFFFFFF, .n2 = 0xFFFFFFFF, .material_name = null }, data.faces[1]);
}

test "ply binary big endian is rejected explicitly" {
    try std.testing.expectError(error.UnsupportedFormat, parsePLYText(std.testing.allocator,
        \\ply
        \\format binary_big_endian 1.0
        \\element vertex 0
        \\end_header
    ));
}

test "ply malformed and truncated input is rejected" {
    try std.testing.expectError(error.MissingData, parsePLYText(std.testing.allocator,
        \\ply
        \\format ascii 1.0
        \\element vertex 1
        \\property float x
        \\property float y
        \\property float z
        \\end_header
        \\0 1
    ));
    const truncated_binary = "ply\n" ++ "format binary_little_endian 1.0\n" ++ "element vertex 1\n" ++ "property float x\n" ++ "property float y\n" ++ "property float z\n" ++ "end_header\n" ++ "\x00\x00\x00\x00\x00\x00\x00\x00";
    try std.testing.expectError(error.MissingData, parsePLYText(std.testing.allocator, truncated_binary));
}
