extends CharacterBody3D

# --- Flight ---
@export_group("Flight")
@export var max_speed = 8.0
@export var accel = 3.0        # lower = more drift
@export var yaw_speed = 2.0

# --- Vision ---
@export_group("Vision")
@export var view_range = 30.0
@export var view_angle = 45.0  # half the camera's field of view, in degrees
@export var always_see_victim = true  # Session 1 (learn to fly): true. Session 2 and final test: false.

# --- Rescue ---
@export_group("Rescue")
@export var rescue_distance = 6.0  # how close (sideways) it must hover over a victim; height doesn't matter

# --- Fuel ---
@export_group("Fuel")
@export var max_fuel = 15.0  # seconds of flight; keep it under the AIController's Reset After time (1000 steps ≈ 16 s)

# --- Altitude ---
@export_group("Altitude")
@export var max_altitude = 25.0  # world height the drone can't climb above (camera needs to see the ground)

@export_group("Training")
@export var oracle_active := false
@export var oracle_flies_in_human_mode := true  # turn off to fly with the keyboard

@onready var ai_controller = $AIController3D
@onready var env = get_parent()
@onready var teacher = $OracleTeacher # Trains the model through behavior cloning

var move_input = Vector3.ZERO  # x = strafe, y = up/down, z = forward/back
var yaw_input = 0.0
var seen_target = null
var last_distance = INF
var visited = {}
var spawn_transform
var fuel = 0.0
var fuel_label


func _ready():
	ai_controller.init(self)
	spawn_transform = global_transform
	fuel = max_fuel

	# Floating fuel readout above the drone (display only, doesn't affect training)
	fuel_label = Label3D.new()
	fuel_label.billboard = BaseMaterial3D.BILLBOARD_ENABLED
	fuel_label.no_depth_test = true
	fuel_label.font_size = 64
	fuel_label.position = Vector3(0, 1.5, 0)
	add_child(fuel_label)

	# Start with a target
	env.spawn_target()


func targets():
	# Only live Target bodies, not their collision children or ones being removed
	return get_tree().get_nodes_in_group("Target").filter(
		func(t): return t is StaticBody3D and not t.is_queued_for_deletion()
	)


func game_over():
	teacher.on_episode_end() # Anneals the coach's weight
	get_tree().call_group("DroneSpawner", "spawn_drone") #Added to support random drone spawn after crash - Owen Ford
	global_transform = spawn_transform
	velocity = Vector3.ZERO
	fuel = max_fuel
	seen_target = null
	last_distance = INF
	visited.clear()
	for t in targets():
		t.queue_free()  # a fresh victim spawns next frame
	ai_controller.reset()


func _physics_process(delta):
	if ai_controller.needs_reset:
		game_over()
		return

	if targets().is_empty():
		env.spawn_target()  # uses the environment's own spawner

	set_input()
	fly(delta)
	look_for_target()
	update_reward(delta)

	if seen_target and flat_distance(seen_target) < rescue_distance:
		rescued()
	elif get_slide_collision_count() > 0 and velocity.length() > 4.0:
		crashed()
	else:
		fuel -= delta
		if fuel <= 0.0:
			out_of_fuel()

	fuel_label.text = "Fuel %d%%" % int(100.0 * max(fuel, 0.0) / max_fuel)


func fly(delta):
	rotate_y(-yaw_input * yaw_speed * delta)
	var target_velocity = global_basis * Vector3(move_input.x, move_input.y, -move_input.z) * max_speed
	# Hard ceiling: it can't climb above max_altitude, so "fly up to stay safe" isn't an option
	if global_position.y >= max_altitude:
		target_velocity.y = min(target_velocity.y, 0.0)
		velocity.y = min(velocity.y, 0.0)
	velocity = velocity.lerp(target_velocity, accel * delta)
	move_and_slide()

	# Visual tilt only, like a real quadcopter
	$DroneMesh.rotation.x = lerp($DroneMesh.rotation.x, -move_input.z * 0.3, 5 * delta)
	$DroneMesh.rotation.z = lerp($DroneMesh.rotation.z, -move_input.x * 0.3, 5 * delta)


func can_see(target):
	var to = target.global_position - global_position
	if to.length() > view_range:
		return false
	var look = (-global_basis.z + Vector3.DOWN * 0.7).normalized()  # camera points forward and down
	if look.angle_to(to) > deg_to_rad(view_angle):
		return false
	# Line of sight: terrain (1) and obstacles (2) block the view
	var query = PhysicsRayQueryParameters3D.create(global_position, target.global_position, 3)
	return get_world_3d().direct_space_state.intersect_ray(query).is_empty()


func look_for_target():
	seen_target = null
	var closest = INF
	for t in targets():
		var d = global_position.distance_to(t.global_position)
		if d < closest and (always_see_victim or can_see(t)):
			seen_target = t
			closest = d


func update_reward(delta: float):
	ai_controller.reward -= 0.6 * delta  # hurry up (-0.01 penalty * 60 frames = -0.6)

	# Small reward for exploring new 5 m areas, so it learns to search.
	# Only x and z count, so climbing straight up doesn't earn exploration reward.
	var cell = Vector2i(floor(global_position.x / 5.0), floor(global_position.z / 5.0))
	if not visited.has(cell):
		visited[cell] = true
		ai_controller.reward += 1.0 # Beats cost of exploration

	# While a victim is in view: plus for moving closer, minus for moving away.
	# Away-and-back cancels out, so it can't farm points.
	if seen_target:
		var d = flat_distance(seen_target)
		if last_distance != INF:
			ai_controller.reward += last_distance - d
		last_distance = d
	else:
		last_distance = INF  # lost sight: start fresh next time it sees one

	# COACH BONUS for following the oracle's motion (as determined by oracle)
	if ai_controller.heuristic == "model" and oracle_active:
		ai_controller.reward += teacher.coach_bonus(move_input, yaw_input, seen_target != null)


# Sideways distance to a target, ignoring height (like hovering over someone)
func flat_distance(target):
	var a = Vector2(global_position.x, global_position.z)
	var b = Vector2(target.global_position.x, target.global_position.z)
	return a.distance_to(b)


func rescued():
	ai_controller.reward += 100.0
	fuel = max_fuel  # a rescue refills the tank
	seen_target.queue_free()  # a fresh victim spawns next frame
	seen_target = null
	last_distance = INF


func crashed():
	ai_controller.done = true
	ai_controller.reward -= 20.0  # worse than running out of fuel, so crashing early never pays
	game_over()


func out_of_fuel():
	ai_controller.done = true
	ai_controller.reward -= 10.0
	game_over()


func set_input():
	if ai_controller.heuristic == "model":
		return

	# Oracle movement during "human" mode (for testing; comment out if manual control is wanted)
	var label: Dictionary = teacher.teacher_step(self) # oracle decision -> move_input/yaw label
	if oracle_flies_in_human_mode and ai_controller.heuristic == "human" and label["teaching"]:# and oracle_flies_in_human_mode:
		move_input = label["move"]
		yaw_input = label["yaw"]
		return

	# Human mode: W/S forward-back, A/D strafe, Space/Shift up-down, Q/E turn
	move_input = Vector3(
		float(Input.is_key_pressed(KEY_D)) - float(Input.is_key_pressed(KEY_A)),
		float(Input.is_key_pressed(KEY_SPACE)) - float(Input.is_key_pressed(KEY_SHIFT)),
		float(Input.is_key_pressed(KEY_W)) - float(Input.is_key_pressed(KEY_S))
	)
	yaw_input = float(Input.is_key_pressed(KEY_E)) - float(Input.is_key_pressed(KEY_Q))
