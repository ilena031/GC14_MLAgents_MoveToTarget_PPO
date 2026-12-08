using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using UnityEngine.InputSystem;

/// <summary>
/// Praktikum 14 — Agent yang belajar bergerak menuju Target dengan PPO.
/// Observation: 5 (arah X, arah Z, jarak, velocity X, velocity Z)
/// Action     : 2 continuous (moveX, moveZ)
/// Reward     : +1 target, -1 jatuh, stepPenalty per step
/// </summary>
public class MoveToTargetAgent : Agent
{
    [Header("References")]
    [SerializeField] private Transform target;

    [Header("Movement")]
    [SerializeField] private float moveForce = 10f;
    [SerializeField] private float maxSpeed = 5f;

    [Header("Spawn Area")]
    [SerializeField] private float spawnRange = 4f;
    [Tooltip("Jarak minimum Agent-Target saat spawn agar episode tidak langsung selesai.")]
    [SerializeField] private float minSpawnDistance = 1.5f;
    [Tooltip("Eksperimen 5: matikan randomisasi Target (Target tetap di fixedTargetPosition).")]
    [SerializeField] private bool randomizeTarget = true;
    [SerializeField] private Vector3 fixedTargetPosition = new Vector3(3f, 0.75f, 3f);

    [Header("Reward")]
    [SerializeField] private float targetReward = 1f;
    [SerializeField] private float fallPenalty = -1f;
    [SerializeField] private float stepPenalty = -0.001f;

    private Rigidbody rb;

    // Statistik evaluasi (dicetak ke Console saat inference / tanpa trainer)
    private static int evalEpisodes, evalSuccess, evalFall;
    private bool episodeStarted;

    public override void Initialize()
    {
        rb = GetComponent<Rigidbody>();

        // Nilai step_penalty bisa ditimpa dari file YAML (environment_parameters)
        // sehingga eksperimen reward tidak perlu build ulang.
        // Jika tidak ada di YAML, dipakai nilai dari Inspector.
        stepPenalty = Academy.Instance.EnvironmentParameters
            .GetWithDefault("step_penalty", stepPenalty);
    }

    public override void OnEpisodeBegin()
    {
        if (episodeStarted) CountEpisode();
        episodeStarted = true;

        // Hentikan gerakan dari episode sebelumnya
        rb.linearVelocity = Vector3.zero;
        rb.angularVelocity = Vector3.zero;

        // Random posisi Target (atau tetap untuk Eksperimen 5)
        target.localPosition = randomizeTarget
            ? RandomPointOnArena(0.75f)
            : fixedTargetPosition;

        // Random posisi Agent, dijaga tidak terlalu dekat dengan Target
        Vector3 agentPos;
        int guard = 0;
        do
        {
            agentPos = RandomPointOnArena(1f);
            guard++;
        }
        while (Vector2.Distance(new Vector2(agentPos.x, agentPos.z),
                                new Vector2(target.localPosition.x, target.localPosition.z))
               < minSpawnDistance && guard < 20);

        transform.localPosition = agentPos;
    }

    private Vector3 RandomPointOnArena(float y)
    {
        return new Vector3(
            Random.Range(-spawnRange, spawnRange),
            y,
            Random.Range(-spawnRange, spawnRange));
    }

    public override void CollectObservations(VectorSensor sensor)
    {
        Vector3 toTarget = target.localPosition - transform.localPosition;
        toTarget.y = 0f; // hanya bidang XZ

        float maxDistance = spawnRange * 2f * 1.414f;

        // Observation 1-2: arah target pada bidang XZ
        Vector3 direction = toTarget.normalized;
        sensor.AddObservation(direction.x);
        sensor.AddObservation(direction.z);

        // Observation 3: jarak target yang dinormalisasi
        sensor.AddObservation(Mathf.Clamp01(toTarget.magnitude / maxDistance));

        // Observation 4-5: kecepatan Agent (dinormalisasi)
        sensor.AddObservation(Mathf.Clamp(rb.linearVelocity.x / maxSpeed, -1f, 1f));
        sensor.AddObservation(Mathf.Clamp(rb.linearVelocity.z / maxSpeed, -1f, 1f));
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        float moveX = Mathf.Clamp(actions.ContinuousActions[0], -1f, 1f);
        float moveZ = Mathf.Clamp(actions.ContinuousActions[1], -1f, 1f);

        rb.AddForce(new Vector3(moveX, 0f, moveZ) * moveForce, ForceMode.Force);

        // Batasi kecepatan horizontal
        Vector3 horizontalVelocity = new Vector3(rb.linearVelocity.x, 0f, rb.linearVelocity.z);
        if (horizontalVelocity.magnitude > maxSpeed)
        {
            horizontalVelocity = horizontalVelocity.normalized * maxSpeed;
            rb.linearVelocity = new Vector3(
                horizontalVelocity.x, rb.linearVelocity.y, horizontalVelocity.z);
        }

        // Penalty kecil agar Agent menyelesaikan tugas secepat mungkin
        AddReward(stepPenalty);

        // Gagal jika jatuh dari platform
        if (transform.localPosition.y < -1f)
        {
            AddReward(fallPenalty);
            evalFall++;
            EndEpisode();
        }
    }

    private void OnTriggerEnter(Collider other)
    {
        if (other.CompareTag("Target"))
        {
            AddReward(targetReward);
            evalSuccess++;
            EndEpisode();
        }
    }

    private static void CountEpisode()
    {
        evalEpisodes++;
        if (!Academy.Instance.IsCommunicatorOn && evalEpisodes % 100 == 0)
        {
            int timeout = evalEpisodes - evalSuccess - evalFall;
            Debug.Log($"[EVAL] episodes={evalEpisodes} success={evalSuccess} " +
                      $"({100f * evalSuccess / evalEpisodes:F1}%) fall={evalFall} timeout={timeout}");
        }
    }

    public override void Heuristic(in ActionBuffers actionsOut)
    {
        ActionSegment<float> actions = actionsOut.ContinuousActions;

        float horizontal = 0f;
        float vertical = 0f;

        if (Keyboard.current != null)
        {
            if (Keyboard.current.aKey.isPressed || Keyboard.current.leftArrowKey.isPressed) horizontal = -1f;
            if (Keyboard.current.dKey.isPressed || Keyboard.current.rightArrowKey.isPressed) horizontal = 1f;
            if (Keyboard.current.sKey.isPressed || Keyboard.current.downArrowKey.isPressed) vertical = -1f;
            if (Keyboard.current.wKey.isPressed || Keyboard.current.upArrowKey.isPressed) vertical = 1f;
        }

        actions[0] = horizontal;
        actions[1] = vertical;
    }
}
