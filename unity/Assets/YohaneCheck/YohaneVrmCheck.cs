#if UNITY_EDITOR
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using UniGLTF;
using UniGLTF.SpringBoneJobs.Blittables;
using UniVRM10;
using UnityEngine;

/// <summary>
/// Press Play: loads every VRM found, runs the checks, writes Result/report.txt and one contact sheet per model, then stops.
/// Models: unity/Models/*.vrm if that folder exists, otherwise the repository's v2/*.vrm.
/// </summary>
public class YohaneVrmCheck : MonoBehaviour
{
    const int TW = 360, BODY_H = 540, COLS = 6;
    public static bool Finished { get { return PlayerPrefs.GetInt("yohane.finished", 0) == 1; } private set { PlayerPrefs.SetInt("yohane.finished", value ? 1 : 0); } }

    static string Root { get { return Path.GetFullPath(Path.Combine(Application.dataPath, "..")); } }
    public static string ResultPath(string f) { return Path.Combine(Root, "Result", f); }

    readonly StringBuilder m_report = new StringBuilder();
    readonly List<string> m_log = new List<string>();
    readonly List<Color32[]> m_tiles = new List<Color32[]>();
    readonly List<int> m_tileH = new List<int>();
    int m_pass, m_total;
    Camera m_cam;
    Vrm10Instance m_vrm;

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void Boot()
    {
        Finished = false;
        new GameObject("YohaneVrmCheck").AddComponent<YohaneVrmCheck>();
    }

    void OnEnable() { Application.logMessageReceived += OnLog; }
    void OnDisable() { Application.logMessageReceived -= OnLog; Time.captureFramerate = 0; }
    void OnLog(string msg, string stack, LogType t)
    {
        if (t != LogType.Log) m_log.Add("[" + t + "] " + msg.Split('\n')[0]);
    }

    IEnumerator Start()
    {
        Directory.CreateDirectory(Path.Combine(Root, "Result"));
        foreach (var l in FindObjectsOfType<Light>()) l.enabled = false;
        foreach (var c in FindObjectsOfType<Camera>()) c.enabled = false;
        RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat; RenderSettings.ambientLight = new Color(.6f, .6f, .6f);
        var key = new GameObject("Key").AddComponent<Light>(); key.type = LightType.Directional; key.intensity = 1f; key.shadows = LightShadows.None;
        key.transform.rotation = Quaternion.LookRotation(-new Vector3(-1f, 2.5f, 3f));
        m_cam = new GameObject("Cam").AddComponent<Camera>(); m_cam.clearFlags = CameraClearFlags.SolidColor; m_cam.backgroundColor = new Color32(0xdd, 0xd9, 0xe6, 255); m_cam.nearClipPlane = .05f; m_cam.farClipPlane = 50f;
        Time.captureFramerate = 60;                                                  // same motion on every machine

        Line("Unity " + Application.unityVersion + " / UniVRM " + PackageVersion.VERSION + " / " + SystemInfo.graphicsDeviceType + " / " + QualitySettings.activeColorSpace);
        var dir = Path.Combine(Root, "Models"); if (!Directory.Exists(dir)) dir = Path.Combine(Root, "..", "v2");
        var files = Directory.Exists(dir) ? Directory.GetFiles(dir, "*.vrm").OrderBy(x => x).ToArray() : new string[0];
        if (files.Length == 0) Line("NO MODELS FOUND in " + dir);
        foreach (var f in files) yield return Guard(CheckOne(f), Path.GetFileName(f));

        Save(); Debug.Log("YohaneVrmCheck: " + m_pass + "/" + m_total + " passed. " + ResultPath("report.txt"));
        Finished = files.Length > 0; PlayerPrefs.Save(); UnityEditor.EditorApplication.isPlaying = false;
    }

    /// <summary>an exception inside one model is reported and does not stop the others</summary>
    IEnumerator Guard(IEnumerator e, string name)
    {
        while (true)
        {
            object cur;
            try { if (!e.MoveNext()) yield break; cur = e.Current; }
            catch (Exception ex) { Check("no exception", false, name + ": " + ex.GetType().Name + " " + ex.Message + "\n" + ex.StackTrace); Save(); yield break; }
            yield return cur;
        }
    }

    IEnumerator CheckOne(string path)
    {
        Line(""); Line("== " + Path.GetFileName(path)); m_log.Clear(); m_tiles.Clear(); m_tileH.Clear();
        var task = Vrm10.LoadPathAsync(path, canLoadVrm0X: false, controlRigGenerationOption: ControlRigGenerationOption.Generate, showMeshes: true);
        while (!task.IsCompleted) yield return null;
        if (task.IsFaulted || task.Result == null) { Check("U1 loads", false, task.IsFaulted ? task.Exception.GetBaseException().ToString() : "null"); yield break; }
        m_vrm = task.Result; yield return Frames(5);
        var errors = m_log.Where(x => !x.StartsWith("[Warning]")).ToArray();
        Check("U1 loads without errors", errors.Length == 0, errors.Length + " errors, " + (m_log.Count - errors.Length) + " warnings"); foreach (var l in m_log.Take(10)) Line("       " + l);

        // humanoid
        var an = m_vrm.GetComponent<Animator>(); var need = new[] { HumanBodyBones.Hips, HumanBodyBones.Spine, HumanBodyBones.Head, HumanBodyBones.LeftUpperArm, HumanBodyBones.RightUpperArm, HumanBodyBones.LeftHand, HumanBodyBones.RightHand, HumanBodyBones.LeftUpperLeg, HumanBodyBones.RightUpperLeg, HumanBodyBones.LeftFoot, HumanBodyBones.RightFoot };
        Transform tmp; var miss = need.Where(b => !m_vrm.TryGetBoneTransform(b, out tmp)).ToArray();
        Check("U2 humanoid avatar", an != null && an.avatar != null && an.avatar.isValid && an.avatar.isHuman && miss.Length == 0, "missing: " + (miss.Length == 0 ? "none" : string.Join(",", miss)));

        // meshes and materials
        var smr = m_vrm.GetComponentsInChildren<SkinnedMeshRenderer>(); foreach (var r in smr) r.updateWhenOffscreen = true;
        var mats = smr.SelectMany(r => r.sharedMaterials).Distinct().ToArray(); var bad = mats.Where(m => m == null || m.shader == null || !m.shader.isSupported || !m.shader.name.Contains("MToon")).Select(m => m == null ? "null" : m.name + ":" + (m.shader == null ? "none" : m.shader.name)).ToArray();
        long tris = smr.Sum(r => { long n = 0; for (int i = 0; i < r.sharedMesh.subMeshCount; i++) n += r.sharedMesh.GetIndexCount(i) / 3; return n; });
        Check("U3 MToon materials", bad.Length == 0, mats.Length + " materials (" + string.Join(", ", mats.Where(m => m != null).Select(m => m.shader.name).Distinct()) + ")" + (bad.Length > 0 ? " bad: " + string.Join(", ", bad) : ""));
        Line("       " + tris + " triangles, " + smr.Length + " skinned meshes, " + smr.SelectMany(r => r.bones).Where(b => b != null).Distinct().Count() + " bones, height " + smr.Max(r => r.bounds.max.y).ToString("F2") + " m");

        // body tiles
        Rest(); Design(); yield return Frames(90);
        yield return Shot(0, .83f, 5, .83f, 1.75f, BODY_H); yield return Shot(3, .83f, 4, .83f, 1.75f, BODY_H); yield return Shot(5, .83f, 0, .83f, 1.75f, BODY_H); yield return Shot(0, .83f, -5, .83f, 1.75f, BODY_H);

        // spring bones: hang still, move with the body, come to rest again
        var springs = m_vrm.SpringBone.Springs; var tips = springs.Select(s => s.Joints.Last(j => j != null).transform).ToArray(); Transform hips; m_vrm.TryGetBoneTransform(HumanBodyBones.Hips, out hips);
        Func<Vector3[]> local = () => tips.Select(t => m_vrm.transform.InverseTransformPoint(t.position)).ToArray();
        var rest = local(); yield return Frames(30); var still = Dist(rest, local());
        var peak = new float[tips.Length]; var low = float.MaxValue;
        for (int i = 0; i < 120; i++)
        {
            m_vrm.transform.position = new Vector3(.18f * Mathf.Sin(i * Mathf.PI * 2 / 40f), 0, 0); yield return null;
            var q = local(); for (int k = 0; k < tips.Length; k++) { peak[k] = Mathf.Max(peak[k], (q[k] - rest[k]).magnitude); low = Mathf.Min(low, q[k].y); }
            if (i == 90) yield return Shot(0, .83f, 5, .83f, 1.75f, BODY_H);
        }
        m_vrm.transform.position = Vector3.zero; yield return Frames(240); var back = Dist(rest, local()); var dead = springs.Where((s, k) => peak[k] < .001f).Select(s => s.Name).ToArray();
        Check("U4 springs swing", springs.Count > 0 && dead.Length == 0 && peak.All(x => !float.IsNaN(x) && x < .8f), springs.Count + " springs, swing " + Cm(peak.Min()) + " to " + Cm(peak.Max()) + (dead.Length > 0 ? ", not moving: " + string.Join(",", dead) : ""));
        Check("U5 springs settle", still.Max() < .005f && back.Max() < .03f, "drift at rest " + Cm(still.Max()) + ", difference after motion " + Cm(back.Max()) + " (" + springs[Array.IndexOf(back, back.Max())].Name + ")");
        m_vrm.Runtime.SpringBone.SetModelLevel(m_vrm.transform, new BlittableModelLevel(new Vector3(1.2f, 0, 0), false, false)); yield return Frames(120); var wind = Dist(rest, local());
        Check("U6 springs react to wind", wind.Max() > .01f, "max " + Cm(wind.Max())); m_vrm.Runtime.SpringBone.SetModelLevel(m_vrm.transform, new BlittableModelLevel(Vector3.zero, false, false));

        // poses
        Rest(); yield return Frames(60); yield return Shot(0, .83f, 5, .83f, 1.75f, BODY_H);
        foreach (var pose in new Action[] { ArmsUp, ArmsForward, Squat, Sit, Walk, Twist }) { Rest(); pose(); yield return Frames(90); yield return Shot(pose == Twist ? -3 : 3, .83f, pose == Twist ? -4 : 4, .83f, 1.95f, BODY_H); }

        // expressions: each one must move the mesh, and nothing may stay behind
        Rest(); Design(); yield return Frames(90); var look = new Dictionary<string, Vector2> { { "lookUp", new Vector2(0, 30) }, { "lookDown", new Vector2(0, -30) }, { "lookLeft", new Vector2(-30, 0) }, { "lookRight", new Vector2(30, 0) } };
        var ex = m_vrm.Runtime.Expression; var idle = new List<string>(); var stuck = new List<string>(); m_vrm.LookAtTargetType = VRM10ObjectLookAt.LookAtTargetTypes.YawPitchValue; Look(Vector2.zero); yield return Frames(3); var zero = Weights(smr);
        var keys = ex.ExpressionKeys.OrderBy(k => (int)k.Preset).ToArray();
        foreach (var k in keys)
        {
            var isLook = look.ContainsKey(k.Name); if (isLook) Look(look[k.Name]); else ex.SetWeight(k, 1f);
            yield return Frames(3); var w = Weights(smr); var d = w.Select((x, i) => Mathf.Abs(x - zero[i])).Max(); if (d < 1f && k.Preset != ExpressionPreset.neutral) idle.Add(k.Name);
            yield return Shot(0, 1.47f, 5, 1.47f, .42f, TW);
            if (isLook) Look(Vector2.zero); else ex.SetWeight(k, 0f); yield return Frames(3); if (Weights(smr).Select((x, i) => Mathf.Abs(x - zero[i])).Max() > .1f) stuck.Add(k.Name);
        }
        Check("U7 expressions", keys.Length >= 17 && idle.Count == 0 && stuck.Count == 0, keys.Length + " expressions" + (idle.Count > 0 ? ", no effect: " + string.Join(",", idle) : "") + (stuck.Count > 0 ? ", does not reset: " + string.Join(",", stuck) : ""));
        var late = m_log.Where(x => !x.StartsWith("[Warning]")).Distinct().ToArray(); Check("U8 no errors while running", late.Length == 0, late.Length + " errors"); foreach (var l in late.Take(10)) Line("       " + l);

        Sheet(ResultPath("sheet_" + Path.GetFileNameWithoutExtension(path) + ".png")); Destroy(m_vrm.gameObject); m_vrm = null; yield return Frames(3); Save();
    }

    // ---------------------------------------------------------------- pose helpers (angles as in v2/vrm_viewer.html; x is mirrored, so y and z change sign)
    void R(HumanBodyBones b, float x, float y, float z)
    {
        var t = m_vrm.Runtime.ControlRig.GetBoneTransform(b); if (t == null) return;
        t.localRotation = Quaternion.AngleAxis(x * Mathf.Rad2Deg, Vector3.right) * Quaternion.AngleAxis(-y * Mathf.Rad2Deg, Vector3.up) * Quaternion.AngleAxis(-z * Mathf.Rad2Deg, Vector3.forward);
    }
    Vector3? m_hips;
    void Hips(float dy) { var t = m_vrm.Runtime.ControlRig.GetBoneTransform(HumanBodyBones.Hips); t.localPosition = m_hips.Value + new Vector3(0, dy, 0); }
    void Rest()
    {
        var rig = m_vrm.Runtime.ControlRig; if (m_rigOf != m_vrm) { m_rigOf = m_vrm; m_hips = rig.GetBoneTransform(HumanBodyBones.Hips).localPosition; }
        foreach (var b in rig.Bones.Keys.ToArray()) R(b, 0, 0, 0); Hips(0);
    }
    Vrm10Instance m_rigOf;
    void Arms(float u, float l) { R(HumanBodyBones.LeftUpperArm, 0, 0, -u); R(HumanBodyBones.RightUpperArm, 0, 0, u); R(HumanBodyBones.LeftLowerArm, 0, 0, -l); R(HumanBodyBones.RightLowerArm, 0, 0, l); }
    void Design() { Arms(1.1292f, .0798f); }
    void ArmsUp() { Arms(-1.25f, 0); }
    void ArmsForward() { R(HumanBodyBones.LeftUpperArm, 0, -1.45f, 0); R(HumanBodyBones.RightUpperArm, 0, 1.45f, 0); R(HumanBodyBones.LeftLowerArm, 0, -.6f, 0); R(HumanBodyBones.RightLowerArm, 0, .6f, 0); }
    void Legs(float up, float lo, float foot, float open)
    {
        R(HumanBodyBones.LeftUpperLeg, up, 0, -open); R(HumanBodyBones.RightUpperLeg, up, 0, open); R(HumanBodyBones.LeftLowerLeg, lo, 0, 0); R(HumanBodyBones.RightLowerLeg, lo, 0, 0); R(HumanBodyBones.LeftFoot, foot, 0, 0); R(HumanBodyBones.RightFoot, foot, 0, 0);
    }
    void Squat() { Design(); Legs(-1.75f, 2.3f, -.5f, .25f); Hips(-.42f); R(HumanBodyBones.Spine, .45f, 0, 0); R(HumanBodyBones.Head, -.3f, 0, 0); }
    void Sit() { Design(); Legs(-1.5f, 1.5f, 0, 0); Hips(-.36f); }
    void Walk()
    {
        Design(); R(HumanBodyBones.LeftUpperLeg, -.55f, 0, 0); R(HumanBodyBones.LeftLowerLeg, .7f, 0, 0); R(HumanBodyBones.RightUpperLeg, .4f, 0, 0); R(HumanBodyBones.RightLowerLeg, .3f, 0, 0);
        R(HumanBodyBones.LeftUpperArm, .4f, 0, -1.1292f); R(HumanBodyBones.RightUpperArm, -.4f, 0, 1.1292f);
    }
    void Twist() { Design(); R(HumanBodyBones.Spine, 0, .5f, 0); R(HumanBodyBones.Chest, 0, .3f, 0); R(HumanBodyBones.Neck, 0, .4f, 0); R(HumanBodyBones.Head, 0, .3f, 0); }
    void Look(Vector2 yawPitch) { m_vrm.Runtime.LookAt.LookAtInput = new LookAtInput { YawPitch = new LookAtEyeDirection(yawPitch.x, yawPitch.y) }; }

    // ---------------------------------------------------------------- measuring, pictures, report
    static float[] Weights(SkinnedMeshRenderer[] smr) { return smr.SelectMany(r => Enumerable.Range(0, r.sharedMesh.blendShapeCount).Select(i => r.GetBlendShapeWeight(i))).DefaultIfEmpty(0f).ToArray(); }
    static float[] Dist(Vector3[] a, Vector3[] b) { return a.Select((x, i) => (x - b[i]).magnitude).ToArray(); }
    static string Cm(float m) { return (m * 100).ToString("F1") + " cm"; }
    static IEnumerator Frames(int n) { for (int i = 0; i < n; i++) yield return null; }

    /// <summary>orthographic picture; x is given as in the web viewer (character's left = +)</summary>
    IEnumerator Shot(float x, float y, float z, float ty, float size, int h)
    {
        yield return new WaitForEndOfFrame();
        var rt = RenderTexture.GetTemporary(new RenderTextureDescriptor(TW, h, RenderTextureFormat.ARGB32, 24) { msaaSamples = 4, sRGB = QualitySettings.activeColorSpace == UnityEngine.ColorSpace.Linear });
        m_cam.orthographic = true; m_cam.orthographicSize = size / 2; m_cam.transform.position = new Vector3(-x, y, z); m_cam.transform.LookAt(new Vector3(0, ty, 0)); m_cam.targetTexture = rt; m_cam.Render(); m_cam.targetTexture = null;
        var tex = new Texture2D(TW, h, TextureFormat.RGB24, false); var old = RenderTexture.active; RenderTexture.active = rt; tex.ReadPixels(new Rect(0, 0, TW, h), 0, 0); tex.Apply(); RenderTexture.active = old; RenderTexture.ReleaseTemporary(rt);
        m_tiles.Add(tex.GetPixels32()); m_tileH.Add(h); Destroy(tex);
    }

    void Sheet(string file)
    {
        var rows = new List<List<int>>(); foreach (var g in Enumerable.Range(0, m_tiles.Count).GroupBy(i => m_tileH[i])) for (int i = 0; i < g.Count(); i += COLS) rows.Add(g.Skip(i).Take(COLS).ToList());
        int H = rows.Sum(r => m_tileH[r[0]]); var outp = new Texture2D(TW * COLS, H, TextureFormat.RGB24, false); outp.SetPixels32(Enumerable.Repeat((Color32)m_cam.backgroundColor, TW * COLS * H).ToArray()); int y = H;
        foreach (var r in rows) { int h = m_tileH[r[0]]; y -= h; for (int c = 0; c < r.Count; c++) outp.SetPixels32(c * TW, y, TW, h, m_tiles[r[c]]); }
        outp.Apply(); File.WriteAllBytes(file, outp.EncodeToPNG()); Destroy(outp);
    }

    void Line(string s) { m_report.AppendLine(s); }
    void Check(string name, bool ok, string detail) { m_total++; if (ok) m_pass++; Line((ok ? "PASS  " : "FAIL  ") + name + "  -  " + detail); }
    void Save() { File.WriteAllText(ResultPath("report.txt"), m_report + "\n" + m_pass + "/" + m_total + " passed\n", new UTF8Encoding(true)); }
}
#endif
