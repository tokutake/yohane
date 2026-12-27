using System.IO;
using UnityEditor;
using UnityEngine;

/// <summary>MToon is designed for linear colour; a fresh project may start in gamma.</summary>
[InitializeOnLoad]
public static class YohaneProjectSetup
{
    static YohaneProjectSetup()
    {
        if (PlayerSettings.colorSpace != ColorSpace.Linear) PlayerSettings.colorSpace = ColorSpace.Linear;
        EditorApplication.playModeStateChanged += s =>
        {
            var sheet = YohaneVrmCheck.ResultPath("report.txt");
            if (s == PlayModeStateChange.EnteredEditMode && YohaneVrmCheck.Finished && File.Exists(sheet)) EditorUtility.RevealInFinder(sheet);
        };
    }

    [MenuItem("Yohane/Run VRM check")]
    public static void Run() { EditorApplication.isPlaying = true; }
}
