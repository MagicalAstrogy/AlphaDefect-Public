using System.Reflection;
using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Modding;
using shadowversebydmod.Scripts.Utils;

namespace Sts2Headless;

/// <summary>Acceleration for the pinned, single-player 0.115.0 runner only.
/// All hooks remain enabled. An unknown build or mod uses the stock path.</summary>
internal static class RunnerOptimizations
{
    internal static bool Enabled { get; private set; }
    internal static bool ReuseChoices => _share && FullList();
    internal static Func<bool> FullList { get; private set; } = static () => false;
    static bool _share;
    static Action? _refresh;
    static readonly Guid Version169 = new("47775600-b516-475f-9676-4015c4a7671d");
    static readonly Guid Version170 = new("6e646bde-3dfb-48b5-abf2-62c19ece7158");
    static readonly string[] Hooks169 =
        ["event_binder", "resonance_initialization", "shuffle_order", "the_shadowverse"];
    static readonly string[] Hooks170 = [.. Hooks169, "the_world_sandbox"];
    internal static readonly bool Audit = Environment.GetEnvironmentVariable("STS2_AUDIT_RUNNER") == "1";

    // A known module and its own subscriber set form a pair. Never infer a
    // compatible release from the number of active listeners or the manifest.
    internal static ReadOnlySpan<string> ExpectedHooks(Guid module) =>
        module == Version169 ? Hooks169 : module == Version170 ? Hooks170 : [];

    // The simulated scene tree never sends ProcessFrame. RitsuLib's queue
    // of pending visual predicates otherwise retains cards, their owners
    // and the entire history of previous runs. Its own drain clears the
    // queue under lock and returns immediately for a headless root.
    internal static void DrainVisualRequests() => _refresh?.Invoke();

    internal static void Install(Harmony h, Assembly runtime)
    {
        if (Environment.GetEnvironmentVariable("STS2_NO_PERF") != null ||
            Environment.GetEnvironmentVariable("STS2_NO_PERF_HOOKS") != null ||
            Environment.GetEnvironmentVariable("STS2_NO_RUNNER_OPT") != null ||
            runtime.ManifestModule.ModuleVersionId != new Guid("179acb8d-d2d4-47d8-9e93-c87955cee5bb") ||
            typeof(CombatState).Module.ModuleVersionId != new Guid("9f2b9c3e-ec54-4f55-9fe6-67693360b7b3") ||
            typeof(MinionLib.Action.ActionModel).Module.ModuleVersionId != new Guid("17f5f58d-4672-401b-81cb-38ec59d03bf2") ||
            ExpectedHooks(typeof(EndTurnRepeatHelper).Module.ModuleVersionId).IsEmpty ||
            ModManager.Mods.Any(m => m.state == ModLoadState.Loaded &&
                m.manifest?.id is not ("STS2-RitsuLib" or "MinionLib" or "shadowversebydmod"))) return;

        // Default capability modifiers require full listener traversal for every
        // query. The flag is monotone for this RitsuLib release.
        var flag = runtime.GetType("STS2RitsuLib.Models.Capabilities.ModelCapabilityDefaults")
            ?.GetProperty("HasAnyModifiers", BindingFlags.Static | BindingFlags.NonPublic);
        if (flag?.PropertyType != typeof(bool) || flag.GetMethod == null) return;
        FullList = flag.GetMethod.CreateDelegate<Func<bool>>();
        Enabled = true;
        var flush = runtime.GetType("STS2RitsuLib.Scaffolding.Content.Patches.RuntimeAssetRefreshCoordinator")
            ?.GetMethod("FlushPending", BindingFlags.NonPublic | BindingFlags.Static, null, Type.EmptyTypes, null);
        if (flush?.ReturnType == typeof(void) && Environment.GetEnvironmentVariable("STS2_NO_VISUAL_DRAIN") == null)
            _refresh = flush.CreateDelegate<Action>();
        _share = Environment.GetEnvironmentVariable("STS2_NO_CHOICE_MEMO") == null;
        VerifiedRepeat.Install(h, runtime);
        HookStorage.Install(h, runtime);
        StableOrder.Install(h, runtime);
        FullListeners.Install(h, runtime);
        HeadlessPiles.Install(h, runtime);
        SlugCache.Install(h, runtime);
        FastTargets.Install(h, runtime);
        IdentifierCache.Install(h, runtime);
        PreviewSlots.Install(h, runtime);
        PrintedVariables.Install(h, runtime);
        PoolDigest.Install(h, runtime);
        EmptyEvents.Install(h, runtime);
        if (Audit) Report(h);
        Console.Error.WriteLine("[runner] Fast previews and legal action enumeration enabled");
    }

    static void Report(Harmony h)
    {
        // Count actual installed patch methods, including nested generic
        // StableOrder.Cache<T>, rather than successful calls to Install().
        var patches = new SortedDictionary<string, int>();
        foreach (var original in h.GetPatchedMethods())
        {
            if (Harmony.GetPatchInfo(original) is not { } info) continue;
            foreach (var patch in info.Prefixes.Concat(info.Postfixes).Concat(info.Transpilers))
            {
                var t = patch.PatchMethod.DeclaringType;
                if (patch.owner != h.Id || t?.Assembly != typeof(RunnerOptimizations).Assembly) continue;
                while (t.DeclaringType != null) t = t.DeclaringType;
                patches[t.Name] = patches.GetValueOrDefault(t.Name) + 1;
            }
        }
        Console.Error.WriteLine($"[runner-audit] module={typeof(EndTurnRepeatHelper).Module.ModuleVersionId} full={FullList()} choices={ReuseChoices} drain={_refresh != null} patches={System.Text.Json.JsonSerializer.Serialize(patches)}");
    }
}
