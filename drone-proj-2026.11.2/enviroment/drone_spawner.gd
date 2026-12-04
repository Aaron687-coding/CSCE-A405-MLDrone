extends Node3D

@export var drone: CharacterBody3D
@export var spawn_index: int = -1 # -1 = random marker, 0+ = specific marker for repeatable runs

func _ready() -> void:
	add_to_group("DroneSpawner")
	call_deferred("spawn_drone")

func spawn_drone(index: int = spawn_index) -> void:
	if drone == null:
		push_error("Drone is not assigned.")
		return

	var markers: Array[Marker3D] = []
	for child in get_children():
		if child is Marker3D:
			markers.append(child)

	if markers.is_empty():
		push_error("No Marker3D children found under DroneSpawns.")
		return

	var chosen: Marker3D = markers[index] if (index >= 0 and index < markers.size()) else markers.pick_random()
	var new_transform := Transform3D(Basis.IDENTITY, chosen.global_position)
	
	if "spawn_transform" in drone:
		drone.set("spawn_transform", new_transform)
	drone.global_transform = new_transform
	drone.velocity = Vector3.ZERO
