using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;

/// <summary>
/// Otomatisasi setup Praktikum 14 (Langkah 6–15 + 25 di modul).
/// Menu: Tools > P14 ML-Agents > ...
/// Bisa juga dipanggil batchmode: -executeMethod P14SceneBuilder.BuildAll
/// </summary>
public static class P14SceneBuilder
{
    const string ScenePath         = "Assets/Scenes/MLAgents_MoveToTarget.unity";
    const string ParallelScenePath = "Assets/Scenes/MLAgents_MoveToTarget_Parallel.unity";
    const string PrefabPath        = "Assets/Prefabs/TrainingArea.prefab";
    const string ModelPath         = "Assets/Models/MoveToTarget.onnx";
    const string MatDir            = "Assets/Materials";
    static string BuildPath => System.Environment.GetEnvironmentVariable("P14_BUILD_PATH") ?? "Builds/MoveToTarget/MoveToTarget.app";
    const int    ParallelAreas     = 8;
    const float  AreaSpacing       = 15f;

    [MenuItem("Tools/P14 ML-Agents/1. Build Scenes + Prefab")]
    public static void BuildScenes()
    {
        EnsureTag("Target");
        GameObject prefab = BuildPrefab();

        // Scene utama: 1 TrainingArea (untuk Heuristic test, training editor, inference)
        var scene = EditorSceneManager.NewScene(NewSceneSetup.DefaultGameObjects, NewSceneMode.Single);
        var area = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
        area.name = "TrainingArea";
        SetupCamera(new Vector3(0f, 12f, -10f), new Vector3(50f, 0f, 0f));
        EditorSceneManager.SaveScene(scene, ScenePath);

        // Scene parallel: 8 TrainingArea (Langkah 25) untuk training lebih cepat
        var pScene = EditorSceneManager.NewScene(NewSceneSetup.DefaultGameObjects, NewSceneMode.Single);
        for (int i = 0; i < ParallelAreas; i++)
        {
            var a = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
            a.name = $"TrainingArea_{i + 1:00}";
            a.transform.position = new Vector3((i % 4) * AreaSpacing, 0f, (i / 4) * AreaSpacing);
        }
        SetupCamera(new Vector3(22.5f, 40f, -15f), new Vector3(60f, 0f, 0f));
        EditorSceneManager.SaveScene(pScene, ParallelScenePath);

        EditorSceneManager.OpenScene(ScenePath);
        AssetDatabase.SaveAssets();
        Debug.Log("[P14] Scenes + prefab dibuat.");
    }

    [MenuItem("Tools/P14 ML-Agents/2. Build Standalone Player (macOS)")]
    public static void BuildPlayer()
    {
        PlayerSettings.runInBackground = true;
        PlayerSettings.fullScreenMode = FullScreenMode.Windowed;
        PlayerSettings.defaultScreenWidth = 960;
        PlayerSettings.defaultScreenHeight = 540;
        var report = BuildPipeline.BuildPlayer(new BuildPlayerOptions
        {
            scenes = new[] { ParallelScenePath },
            locationPathName = BuildPath,
            target = BuildTarget.StandaloneOSX,
            options = BuildOptions.None,
        });
        Debug.Log($"[P14] Build result: {report.summary.result} -> {BuildPath}");
        if (Application.isBatchMode && report.summary.result != UnityEditor.Build.Reporting.BuildResult.Succeeded)
            EditorApplication.Exit(1);
    }

    public static void BuildAll()
    {
        BuildScenes();
        BuildPlayer();
    }

    /// Langkah 22–23: pasang MoveToTarget.onnx ke prefab dan set Inference Only.
    [MenuItem("Tools/P14 ML-Agents/3. Assign Model + Inference Only")]
    public static void AssignModel()
    {
        AssetDatabase.ImportAsset(ModelPath, ImportAssetOptions.ForceUpdate);
        var model = AssetDatabase.LoadMainAssetAtPath(ModelPath);
        if (model == null) { Debug.LogError($"[P14] Model tidak ditemukan di {ModelPath}"); return; }

        var root = PrefabUtility.LoadPrefabContents(PrefabPath);
        var bp = root.GetComponentInChildren<BehaviorParameters>();
        var so = new SerializedObject(bp);
        so.FindProperty("m_Model").objectReferenceValue = model;
        so.FindProperty("m_BehaviorType").intValue = (int)BehaviorType.InferenceOnly;
        so.ApplyModifiedPropertiesWithoutUndo();
        PrefabUtility.SaveAsPrefabAsset(root, PrefabPath);
        PrefabUtility.UnloadPrefabContents(root);
        AssetDatabase.SaveAssets();
        Debug.Log("[P14] Model dipasang, Behavior Type = Inference Only.");
    }

    /// Kembalikan ke mode training (Behavior Type = Default, model tetap terpasang).
    [MenuItem("Tools/P14 ML-Agents/4. Set Behavior Type = Default (training)")]
    public static void SetDefault() => SetBehaviorType(BehaviorType.Default);

    [MenuItem("Tools/P14 ML-Agents/5. Set Behavior Type = Heuristic Only (WASD)")]
    public static void SetHeuristic() => SetBehaviorType(BehaviorType.HeuristicOnly);

    static void SetBehaviorType(BehaviorType type)
    {
        var root = PrefabUtility.LoadPrefabContents(PrefabPath);
        var so = new SerializedObject(root.GetComponentInChildren<BehaviorParameters>());
        so.FindProperty("m_BehaviorType").intValue = (int)type;
        so.ApplyModifiedPropertiesWithoutUndo();
        PrefabUtility.SaveAsPrefabAsset(root, PrefabPath);
        PrefabUtility.UnloadPrefabContents(root);
        Debug.Log($"[P14] Behavior Type = {type}");
    }

    // ---------------------------------------------------------------------

    static GameObject BuildPrefab()
    {
        Directory.CreateDirectory(MatDir);
        var groundMat = MakeMat("Ground", new Color(0.55f, 0.6f, 0.65f));
        var agentMat  = MakeMat("Agent",  new Color(0.2f, 0.45f, 0.95f));
        var targetMat = MakeMat("Target", new Color(0.95f, 0.75f, 0.1f));

        var area = new GameObject("TrainingArea");

        var ground = GameObject.CreatePrimitive(PrimitiveType.Cube);
        ground.name = "Ground";
        ground.transform.SetParent(area.transform, false);
        ground.transform.localScale = new Vector3(10f, 0.5f, 10f);
        ground.GetComponent<Renderer>().sharedMaterial = groundMat;

        var target = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
        target.name = "Target";
        target.tag = "Target";
        target.transform.SetParent(area.transform, false);
        target.transform.localPosition = new Vector3(3f, 0.75f, 3f);
        target.transform.localScale = new Vector3(0.8f, 0.25f, 0.8f);
        target.GetComponent<Collider>().isTrigger = true;
        target.GetComponent<Renderer>().sharedMaterial = targetMat;

        var agentGo = GameObject.CreatePrimitive(PrimitiveType.Sphere);
        agentGo.name = "Agent";
        agentGo.transform.SetParent(area.transform, false);
        agentGo.transform.localPosition = new Vector3(0f, 1f, 0f);
        agentGo.GetComponent<Renderer>().sharedMaterial = agentMat;

        var rb = agentGo.AddComponent<Rigidbody>();
        rb.mass = 1f;
        rb.linearDamping = 0.5f;
        rb.angularDamping = 0.5f;
        rb.useGravity = true;
        rb.collisionDetectionMode = CollisionDetectionMode.Continuous;

        // Agent membawa [RequireComponent(BehaviorParameters)] → BP ikut ditambahkan
        var agent = agentGo.AddComponent<MoveToTargetAgent>();
        agent.MaxStep = 500;
        var agentSo = new SerializedObject(agent);
        agentSo.FindProperty("target").objectReferenceValue = target.transform;
        agentSo.ApplyModifiedPropertiesWithoutUndo();

        var bp = agentGo.GetComponent<BehaviorParameters>();
        bp.BehaviorName = "MoveToTarget";
        bp.BrainParameters.VectorObservationSize = 5;
        bp.BrainParameters.NumStackedVectorObservations = 1;
        bp.BrainParameters.ActionSpec = ActionSpec.MakeContinuous(2);
        bp.BehaviorType = BehaviorType.Default;

        var dr = agentGo.AddComponent<DecisionRequester>();
        dr.DecisionPeriod = 5;
        dr.TakeActionsBetweenDecisions = true;

        Directory.CreateDirectory("Assets/Prefabs");
        var prefab = PrefabUtility.SaveAsPrefabAsset(area, PrefabPath);
        Object.DestroyImmediate(area);
        return prefab;
    }

    static Material MakeMat(string name, Color c)
    {
        string path = $"{MatDir}/P14_{name}.mat";
        var mat = AssetDatabase.LoadAssetAtPath<Material>(path);
        if (mat == null)
        {
            var shader = Shader.Find("Universal Render Pipeline/Lit") ?? Shader.Find("Standard");
            mat = new Material(shader);
            AssetDatabase.CreateAsset(mat, path);
        }
        mat.color = c;
        EditorUtility.SetDirty(mat);
        return mat;
    }

    static void SetupCamera(Vector3 pos, Vector3 euler)
    {
        var cam = Camera.main;
        if (cam == null) return;
        cam.transform.position = pos;
        cam.transform.eulerAngles = euler;
    }

    static void EnsureTag(string tag)
    {
        var tagManager = new SerializedObject(
            AssetDatabase.LoadAllAssetsAtPath("ProjectSettings/TagManager.asset")[0]);
        var tags = tagManager.FindProperty("tags");
        for (int i = 0; i < tags.arraySize; i++)
            if (tags.GetArrayElementAtIndex(i).stringValue == tag) return;
        tags.InsertArrayElementAtIndex(tags.arraySize);
        tags.GetArrayElementAtIndex(tags.arraySize - 1).stringValue = tag;
        tagManager.ApplyModifiedPropertiesWithoutUndo();
    }
}
