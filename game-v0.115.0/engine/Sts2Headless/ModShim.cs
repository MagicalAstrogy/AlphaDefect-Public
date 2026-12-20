using System.Reflection;
using MegaCrit.Sts2.Core.Multiplayer.Serialization;
using MegaCrit.Sts2.Core.Timeline;
using Godot;
using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2Headless;

/// <summary>
/// 无头模组适配层：
/// 1. 提供纯 System.IO 的 IModManagerFileIo（不走 Godot FileAccessStream）；
/// 2. 在 shadowversebydmod.dll 载入但尚未调用 Entry.Init() 时，先置空纯表现/音频/GPU 粒子初始化入口，避免分配原生 Godot 节点；
/// 3. 模组全部载入后，把模组对 sts2 界面命名空间的调用同样扫入 UiCallStubber。
/// </summary>
public static class ModShim
{
    static readonly Harmony H = new("sts2headless.mods");
    static readonly HashSet<string> PatchedAssemblies = new(StringComparer.Ordinal);

    public sealed class DiskModFileIo : IModManagerFileIo
    {
        public string[] GetFilesAt(string path)
        {
            string p = VirtualFs.Map(path);
            return Directory.Exists(p) ? Directory.GetFiles(p).Select(Path.GetFileName).ToArray()! : Array.Empty<string>();
        }

        public string[] GetDirectoriesAt(string path)
        {
            string p = VirtualFs.Map(path);
            return Directory.Exists(p) ? Directory.GetDirectories(p).Select(Path.GetFileName).ToArray()! : Array.Empty<string>();
        }

        public bool FileExists(string path) => File.Exists(VirtualFs.Map(path));

        public bool DirectoryExists(string path) => Directory.Exists(VirtualFs.Map(path));

        public Stream OpenStream(string path, Godot.FileAccess.ModeFlags mode)
        {
            string p = VirtualFs.Map(path);
            return mode switch
            {
                Godot.FileAccess.ModeFlags.Read => File.OpenRead(p),
                Godot.FileAccess.ModeFlags.Write => OpenWrite(p),
                _ => File.Open(p, FileMode.OpenOrCreate, System.IO.FileAccess.ReadWrite),
            };
        }

        static Stream OpenWrite(string p)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(p)!);
            return File.Create(p);
        }

        public void MakeDirRecursive(string path) => Directory.CreateDirectory(VirtualFs.Map(path));

        public Error CopyFile(string sourcePath, string destinationPath)
        {
            string src = VirtualFs.Map(sourcePath), dst = VirtualFs.Map(destinationPath);
            if (!File.Exists(src)) return Error.FileNotFound;
            Directory.CreateDirectory(Path.GetDirectoryName(dst)!);
            File.Copy(src, dst, overwrite: true);
            return Error.Ok;
        }
    }

    public static void InstallBeforeMods()
    {
        // v0.115 looks up a Godot Variant during mod initialization. In a headless
        // process, map the standard log location inside the private run directory.
        var logPath = AccessTools.Field(typeof(ModHelper), "_logPath")
            ?? throw new MissingFieldException(typeof(ModHelper).FullName, "_logPath");
        if (logPath.GetValue(null) == null)
            logPath.SetValue(null, VirtualFs.Map("user://logs/godot.log"));
        // 防止 ReadyToRun / 分层 JIT 把未打补丁的 ModelDb.GetEntry 内联进 ModelDb.GetId，确保 RitsuLib 对 GetEntry 的后缀始终生效
        H.Patch(AccessTools.Method(typeof(MegaCrit.Sts2.Core.Models.ModelDb), nameof(MegaCrit.Sts2.Core.Models.ModelDb.GetId), new[] { typeof(Type) }),
            prefix: new HarmonyMethod(typeof(ModShim).GetMethod(nameof(ModelDbGetIdViaGetEntry), BindingFlags.NonPublic | BindingFlags.Static)));
        AppDomain.CurrentDomain.AssemblyLoad += OnAssemblyLoad;
        foreach (var asm in AppDomain.CurrentDomain.GetAssemblies())
            TryPatchLoadedMod(asm);
    }

    static bool ModelDbGetIdViaGetEntry(Type type, ref MegaCrit.Sts2.Core.Models.ModelId __result)
    {
        __result = new MegaCrit.Sts2.Core.Models.ModelId(
            MegaCrit.Sts2.Core.Models.ModelDb.GetCategory(type),
            MegaCrit.Sts2.Core.Models.ModelDb.GetEntry(type));
        return false;
    }

    public static void InstallAfterMods()
    {
        AlbertaCalamityAction.Install();
        FixedBossHands.Install(H);
        KingRoute.Install(H);
        // The game fires DeferredInitializationCompletedEvent from its UI startup.
        // A headless run skips that event; install the same card-limit rewrites before play.
        var ritsu = typeof(STS2RitsuLib.Combat.HandSize.MaxHandSizeCalculator).Assembly;
        InstallSavedPropertyFinalization(ritsu);
        NativeHookBuffers.Install(H, ritsu);
        RunnerOptimizations.Install(H, ritsu);
        var installer = ritsu.GetType("STS2RitsuLib.Combat.HandSize.MaxHandSizePatchInstaller", throwOnError: true)!;
        AccessTools.Method(installer, "EnsurePatched").Invoke(null, null);
        // v0.114 的建局方法多了 isCustom 参数。RitsuLib 0.6.16.1 会跳过旧签名，
        // 导致身份表一直持有往局的模型。在实际建局入口补装库自身的清理前缀。
        var identityPatch = ritsu.GetType("STS2RitsuLib.Models.Identity.Patches.ModModelIdentityRunStateCreatePatch");
        if (identityPatch?.GetMethod("Prefix") is { } resetIdentities)
            foreach (var name in new[] { nameof(RunState.CreateForNewRun), nameof(RunState.CreateForTest) })
            {
                var create = AccessTools.DeclaredMethod(typeof(RunState), name);
                if (Harmony.GetPatchInfo(create)?.Prefixes.Any(p => p.PatchMethod == resetIdentities) != true)
                    H.Patch(create, prefix: new HarmonyMethod(resetIdentities));
            }
        foreach (var asm in AppDomain.CurrentDomain.GetAssemblies())
        {
            string? name = asm.GetName().Name;
            if (name is "MinionLib" or "STS2-RitsuLib" or "STS2-RitsuLib.Runtime" or "shadowversebydmod")
            {
                TryPatchLoadedMod(asm);
                UiCallStubber.Install(H, asm);
            }
            if (name == "shadowversebydmod" && asm.GetType("shadowversebydmod.Scripts.Settings.ShadowverseBydRunSettings") is { } rs)
            {
                // RefreshOptions still rerolls the cards through FakeScreens. The tutorial postfix
                // alone requires a live Godot node to decide whether an overlay should be shown.
                if (asm.GetType("shadowversebydmod.Scripts.Tutorial.ArchetypeTutorialPatches") is { } tutorials
                    && AccessTools.DeclaredMethod(tutorials, "CardRewardRefreshOptionsPostfix") is { } overlay)
                    H.Unpatch(AccessTools.Method(typeof(MegaCrit.Sts2.Core.Nodes.Screens.CardSelection.NCardRewardSelectionScreen),
                        "RefreshOptions"), overlay);
                AccessTools.Field(rs, "<ModVfxEnabled>k__BackingField")?.SetValue(null, false);
                AccessTools.Field(rs, "<LeaderEvolutionPresentationEnabled>k__BackingField")?.SetValue(null, false);
                if (asm.GetType("shadowversebydmod.Scripts.UI.ModVfxMode") is { } vmType)
                    AccessTools.Field(rs, "<VfxMode>k__BackingField")?.SetValue(null, Enum.Parse(vmType, "Disabled"));
                if (asm.GetType("shadowversebydmod.Scripts.Utils.DistributedDamageCmd") is { } damage
                    && AccessTools.DeclaredMethod(damage, "InCombatOrder", [typeof(ICombatState)]) is { } order)
                    H.Patch(order, prefix: new HarmonyMethod(typeof(ModShim), nameof(EmptyFinishedDamageTargets)));
                if (asm.GetType("shadowversebydmod.Scripts.Cards.CardCraft.Elfin.EradicatingArrow") is { } arrow
                    && AccessTools.DeclaredMethod(arrow, "OnPlay") is { } play && AccessTools.AsyncMoveNext(play) is { } move)
                    H.Patch(move, transpiler: new HarmonyMethod(typeof(ModShim), nameof(ArrowTargetCalls)));
                ReplaceAsyncStructDamagePatches(asm);
                PatchPuppetVisuals(asm);
            }
        }
    }

    // RitsuLib normally appends synthetic names on the last gameplay type. If that
    // callback was missed, finish with the same live hasher before the game hashes epochs.
    static FieldInfo? _savedPropertyTypesLeft;
    static FieldInfo? _savedPropertiesComplete;
    static MethodInfo? _finishSavedProperties;

    static void InstallSavedPropertyFinalization(Assembly ritsu)
    {
        var patch = ritsu.GetType("STS2RitsuLib.Interop.Patches.SavedPropertiesTypeCacheInjectionPatch");
        if (patch == null) return;
        _savedPropertyTypesLeft = AccessTools.DeclaredField(patch, "_remainingGameplayTypes");
        _savedPropertiesComplete = AccessTools.DeclaredField(patch, "_completed");
        _finishSavedProperties = AccessTools.DeclaredMethod(patch, "Postfix");
        if (_savedPropertyTypesLeft == null || _savedPropertiesComplete == null || _finishSavedProperties == null) return;
        var parameters = _finishSavedProperties.GetParameters();
        if (parameters.Length is not (1 or 2) || parameters[0].ParameterType.FullName != "System.IO.Hashing.XxHash32"
            || parameters.Length == 2 && parameters[1].ParameterType != typeof(byte[])) return;
        H.Patch(AccessTools.DeclaredMethod(typeof(ModelIdSerializationCache), nameof(ModelIdSerializationCache.Init)),
            transpiler: new HarmonyMethod(typeof(ModShim), nameof(FinalizeBeforeEpochIds)));
    }

    static IEnumerable<CodeInstruction> FinalizeBeforeEpochIds(IEnumerable<CodeInstruction> instructions, MethodBase original)
    {
        var locals = original.GetMethodBody()!.LocalVariables;
        int hash = locals.Single(l => l.LocalType.FullName == "System.IO.Hashing.XxHash32").LocalIndex;
        int buffer = locals.Single(l => l.LocalType == typeof(byte[])).LocalIndex;
        var epochs = AccessTools.PropertyGetter(typeof(EpochModel), nameof(EpochModel.AllEpochs));
        bool inserted = false;
        foreach (var instruction in instructions)
        {
            if (instruction.Calls(epochs))
            {
                yield return CodeInstruction.LoadLocal(hash).MoveLabelsFrom(instruction).MoveBlocksFrom(instruction);
                yield return CodeInstruction.LoadLocal(buffer);
                yield return CodeInstruction.Call(typeof(ModShim), nameof(FinishPendingSavedProperties));
                inserted = true;
            }
            yield return instruction;
        }
        if (!inserted) throw new InvalidOperationException("Cannot locate the end of the saved-property type loop.");
    }

    static void FinishPendingSavedProperties(object hash, byte[] buffer)
    {
        if ((bool)_savedPropertiesComplete!.GetValue(null)!) return;
        _savedPropertyTypesLeft!.SetValue(null, 1);
        var finish = _finishSavedProperties!;
        finish.Invoke(null, finish.GetParameters().Length == 1 ? [hash] : [hash, buffer]);
    }

    // These hooks fade a puppet's scene node after death or revival. The headless room has no node.
    // The same hooks also restore the pet, its HP and its powers, so keep the native continuations.
    static void PatchPuppetVisuals(Assembly asm)
    {
        var patch = new HarmonyMethod(typeof(ModShim), nameof(OptionalPuppetNodeCalls));
        foreach (var (type, method) in new[]
        {
            ("shadowversebydmod.Scripts.Monsters.VictoriaMinion", "AfterDeath"),
            ("shadowversebydmod.Scripts.Cards.CardCraft.Portalcraft.SynchronousHearts", "OnPlay"),
            ("shadowversebydmod.Scripts.Cards.CardCraft.Portalcraft.ZweiSymphonicHeart", "OnPlay"),
        })
        {
            if (asm.GetType(type) is { } model && AccessTools.DeclaredMethod(model, method) is { } hook
                && AccessTools.AsyncMoveNext(hook) is { } move)
                H.Patch(move, transpiler: patch);
        }
    }

    static IEnumerable<CodeInstruction> OptionalPuppetNodeCalls(IEnumerable<CodeInstruction> instructions) =>
        Transpilers.MethodReplacer(instructions, AccessTools.Method(typeof(NCombatRoom), nameof(NCombatRoom.GetCreatureNode), [typeof(Creature)]),
            AccessTools.Method(typeof(ModShim), nameof(OptionalPuppetNode)));

    static NCreature? OptionalPuppetNode(NCombatRoom? room, Creature creature) => room?.GetCreatureNode(creature);

    // An Unkilling trigger can finish the fight between two iterations of the arrow's native combo loop.
    static IEnumerable<CodeInstruction> ArrowTargetCalls(IEnumerable<CodeInstruction> instructions) =>
        Transpilers.MethodReplacer(instructions, AccessTools.PropertyGetter(typeof(ICombatState), nameof(ICombatState.HittableEnemies)),
            AccessTools.Method(typeof(ModShim), nameof(ArrowTargets)));

    static IReadOnlyList<Creature> ArrowTargets(ICombatState? combat) =>
        combat == null && RoomCombatFinished() ? Array.Empty<Creature>() : combat!.HittableEnemies;

    static bool RoomCombatFinished() => !CombatManager.Instance.IsInProgress && !CombatManager.Instance.IsStarting
        && RunManager.Instance.DebugOnlyGetState()?.CurrentRoom is CombatRoom { IsPreFinished: true };

    // After the winning hit, a queued card can resume with no combat and therefore no remaining damage targets.
    static bool EmptyFinishedDamageTargets(ICombatState? __0, ref IReadOnlyList<Creature> __result)
    {
        if (__0 != null || !RoomCombatFinished()) return true;
        __result = Array.Empty<Creature>();
        return false;
    }

    static void OnAssemblyLoad(object? sender, AssemblyLoadEventArgs args) => TryPatchLoadedMod(args.LoadedAssembly);

    static void TryPatchLoadedMod(Assembly asm)
    {
        string? name = asm.GetName().Name;
        if (name == null || !PatchedAssemblies.Add(name)) return;
        if (name == "STS2-RitsuLib.Ui")
        {
            StubMethods(asm, "STS2RitsuLib.Ui.Shell.Theme.RitsuShellThemeRuntime", "ApplyThemeId");
            return;
        }
        if (name == "STS2-RitsuLib.Shared")
        {
            StubMethods(asm, "STS2RitsuLib.Diagnostics.Logging.RitsuDebugLogPipeline", "Initialize");
            StubFileOperationsWrites(asm);
            StubResourcePathTryLoad(asm);
            return;
        }
        if (name is "STS2-RitsuLib" or "STS2-RitsuLib.Runtime")
        {
            StubMethods(asm, "STS2RitsuLib.RitsuLibEmbeddedPngResourceLoader", "EnsureRegistered");
            // No Godot viewport exists in the simulator.
            StubMethods(asm, "STS2RitsuLib.Graphics.RitsuCanvasTextureFilterService", "Initialize");
            StubMethods(asm, "STS2RitsuLib.Diagnostics.Logging.RitsuDebugLogPipeline", "Initialize");
            StubFileOperationsWrites(asm);
            StubResourcePathTryLoad(asm);
            return;
        }
        if (name != "shadowversebydmod") return;

        // 纯表现、音效、着色器预热与界面浮层入口：在 Entry.Init() 之前置空，避免在无头模式下 new Godot.Node()
        StubAllMethods(asm, "shadowversebydmod.Scripts.Utils.SfxPlayer");
        StubAllMethods(asm, "shadowversebydmod.Scripts.Utils.VoicePlayer");
        StubMethods(asm, "shadowversebydmod.Scripts.UI.ShadowverseUiFeedbackService", "Initialize");
        StubMethods(asm, "shadowversebydmod.Scripts.UI.ShadowverseInputEffects", "Initialize");
        StubMethods(asm, "shadowversebydmod.Scripts.Utils.LocalPerformanceDiagnostics", "Initialize");
        StubMethods(asm, "shadowversebydmod.Scripts.Utils.VfxFrameBudget", "Initialize");
        StubMethods(asm, "shadowversebydmod.Scripts.Animations.CardEffects.IdleEffectRenderTargets", "Initialize");
        StubMethods(asm, "shadowversebydmod.Scripts.Animations.CardEffects.ParkedRenderTargets", "Initialize");
        StubMethods(asm, "shadowversebydmod.Scripts.Animations.CardEffects.EffectResidency", "Initialize");
        StubMethods(asm, "shadowversebydmod.Scripts.Utils.ScriptResourceRegistry", "Initialize");
        StubMethods(asm, "shadowversebydmod.Scripts.CardArchetypes.CardArchetypeOverviewButton", "Initialize");
        StubMethods(asm, "shadowversebydmod.Scripts.Utils.CombatCodeWarmup", "Start");
        StubMethods(asm, "shadowversebydmod.Scripts.Utils.ResourceExistence", "WatchPackMounts");
        StubMethods(asm, "shadowversebydmod.Scripts.EvoPoint.EvoPointButtonManager", "CreateButtons");
        StubMethods(asm, "shadowversebydmod.Scripts.Crest.CrestAreaManager", "CreateArea");
        StubMethods(asm, "shadowversebydmod.Scripts.Animations.CardEffects.CardEffectReadiness", "Request");
        StubMethods(asm, "shadowversebydmod.Scripts.Animations.ParticleKernels.SvwbParticleKernels", "Register");
        StubMethods(asm, "shadowversebydmod.Scripts.Rendering.PairedHdrBloom", "Register");
        StubMethods(asm, "shadowversebydmod.Scripts.Settings.ShadowverseBydRunSettings", "RegisterSettingsPage");
        StubMethods(asm, "shadowversebydmod.Scripts.GlobalStates.Telemetry", "Register");
        StubMethods(asm, "shadowversebydmod.Scripts.Hooks.DoroHitVoicePatch", "AfterDamageReceived_Postfix");
        StubMethods(asm, "shadowversebydmod.Scripts.Hooks.CharSelectVoicePatch", "Ready_Postfix", "OnSubmenuOpened_Postfix", "SelectCharacter_Postfix", "BeginRun_Postfix");
        StubMethods(asm, "shadowversebydmod.Scripts.Animations.CardEffects.NonlegendBattleVfx", "OwnsFieldBuffPreparation", "PrepareFieldBuff", "StartFieldBuff");
        StubMethods(asm, "shadowversebydmod.Scripts.Events.SceneBackedEvent",
            "ShouldUpdateEventScene", "GetCurrentEventSceneRoot", "EnsureEventSceneRoot", "EnsureEventSceneAnimator",
            "PlayEventSceneAnimationForPage", "PlayEventSceneAnimationByName", "SetEventSceneMaterial", "TransitionEventSceneMaterial");
    }

    static void StubAllMethods(Assembly asm, string typeName)
    {
        Type? t = asm.GetType(typeName);
        if (t == null) return;
        string[] names = t.GetMethods(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static | BindingFlags.Instance | BindingFlags.DeclaredOnly)
            .Where(m => !m.IsAbstract && !m.ContainsGenericParameters && !m.IsSpecialName)
            .Select(m => m.Name)
            .Distinct(StringComparer.Ordinal)
            .ToArray();
        StubMethods(asm, typeName, names);
    }

    static void StubMethods(Assembly asm, string typeName, params string[] methodNames)
    {
        Type? t = asm.GetType(typeName);
        if (t == null) return;
        var skip = new HarmonyMethod(typeof(ModShim).GetMethod(nameof(SkipVoidOrDefault), BindingFlags.NonPublic | BindingFlags.Static));
        var taskDone = new HarmonyMethod(typeof(ModShim).GetMethod(nameof(SkipTask), BindingFlags.NonPublic | BindingFlags.Static));
        foreach (string name in methodNames)
        {
            foreach (MethodInfo m in t.GetMethods(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static | BindingFlags.Instance | BindingFlags.DeclaredOnly)
                         .Where(m => m.Name == name && !m.IsAbstract && !m.ContainsGenericParameters))
            {
                if (m.ReturnType == typeof(Task)) H.Patch(m, prefix: taskDone);
                else if (EmptyValue.CanProvide(m.ReturnType))
                    H.Patch(m, prefix: new HarmonyMethod(typeof(EmptyValue<>).MakeGenericType(m.ReturnType).GetMethod("Prefix")));
                else H.Patch(m, prefix: skip);
            }
        }
    }

    static void StubFileOperationsWrites(Assembly asm)
    {
        if (asm.GetType("STS2RitsuLib.Utils.FileOperations") is not { } fo) return;
        if (fo.GetNestedType("WriteResult", BindingFlags.Public | BindingFlags.NonPublic) is not { } wrType) return;
        object ok = Activator.CreateInstance(wrType)!;
        AccessTools.PropertySetter(wrType, "Success")?.Invoke(ok, new object[] { true });
        var prefix = new HarmonyMethod(typeof(FixedResult<>).MakeGenericType(wrType).GetMethod("InitAndGetPrefix")!.Invoke(null, new[] { ok }) as MethodInfo);
        foreach (MethodInfo m in fo.GetMethods(BindingFlags.Public | BindingFlags.Static | BindingFlags.DeclaredOnly).Where(m => m.ReturnType == wrType))
            H.Patch(m, prefix: prefix);
    }

    static class FixedResult<T>
    {
        static T? Value;
        public static MethodInfo InitAndGetPrefix(T v) { Value = v; return typeof(FixedResult<T>).GetMethod(nameof(Prefix))!; }
        public static bool Prefix(ref T __result) { __result = Value!; return false; }
    }

    static MethodInfo? _yukariPrevent;

    /// <summary>
    /// Linux .NET 9 下 Harmony 的 DMDEmit 给含嵌套异常块的异步值类型状态机（CreatureCmd.&lt;Damage&gt;d__13 等）打 Transpiler 会在运行期产生空引用（见 DelayPatch.cs 说明）。
    /// 撤销纯演出节奏补丁（SinciroDamagePacingPatch / SeofonPowerPacingPatch）及对 &lt;Damage&gt;d__13.MoveNext 的 Transpiler，
    /// 把 Yukari 的免伤判定改挂在普通静态方法 CreatureCmd.GetDamageResults 与 Hook.BeforeDamageReceived 的前缀上，逻辑完全等价且不碰状态机结构体。
    /// </summary>
    static void ReplaceAsyncStructDamagePatches(Assembly svAsm)
    {
        const BindingFlags flags = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
        foreach (Type host in new[] { typeof(MegaCrit.Sts2.Core.Commands.CreatureCmd), typeof(MegaCrit.Sts2.Core.Commands.PowerCmd) })
        {
            foreach (Type nt in host.GetNestedTypes(BindingFlags.Public | BindingFlags.NonPublic))
            {
                if (!nt.IsValueType) continue;
                if (!nt.Name.StartsWith("<Damage>", StringComparison.Ordinal)
                    && !nt.Name.StartsWith("<Apply>", StringComparison.Ordinal)
                    && !nt.Name.StartsWith("<ModifyAmount>", StringComparison.Ordinal))
                    continue;
                if (nt.GetMethod("MoveNext", flags) is { } mn && Harmony.GetPatchInfo(mn) != null)
                    H.Unpatch(mn, HarmonyPatchType.All);
            }
        }
        _yukariPrevent = svAsm.GetType("shadowversebydmod.Scripts.Utils.HavencraftDamageIntentHelper") is { } yh
            ? AccessTools.Method(yh, "PreventActualDamageAmountIfNeeded")
            : null;
        if (_yukariPrevent != null)
        {
            if (AccessTools.DeclaredMethod(typeof(MegaCrit.Sts2.Core.Commands.CreatureCmd), "GetDamageResults") is { } gdr)
                H.Patch(gdr, prefix: new HarmonyMethod(typeof(ModShim).GetMethod(nameof(YukariGetDamageResultsPrefix), BindingFlags.NonPublic | BindingFlags.Static)));
            if (AccessTools.DeclaredMethod(typeof(MegaCrit.Sts2.Core.Hooks.Hook), nameof(MegaCrit.Sts2.Core.Hooks.Hook.BeforeDamageReceived)) is { } bdr)
                H.Patch(bdr, prefix: new HarmonyMethod(typeof(ModShim).GetMethod(nameof(YukariBeforeDamageReceivedPrefix), BindingFlags.NonPublic | BindingFlags.Static)));
        }
    }

    static void YukariGetDamageResultsPrefix(
        MegaCrit.Sts2.Core.Entities.Creatures.Creature target,
        ref decimal damage,
        MegaCrit.Sts2.Core.ValueProps.ValueProp props,
        MegaCrit.Sts2.Core.Entities.Creatures.Creature? dealer,
        MegaCrit.Sts2.Core.Models.CardModel? cardSource)
    {
        if (_yukariPrevent != null && damage > 0m)
            damage = (decimal)_yukariPrevent.Invoke(null, new object?[] { target, damage, dealer, props, cardSource })!;
    }

    static void YukariBeforeDamageReceivedPrefix(
        MegaCrit.Sts2.Core.Entities.Creatures.Creature target,
        ref decimal amount,
        MegaCrit.Sts2.Core.ValueProps.ValueProp props,
        MegaCrit.Sts2.Core.Entities.Creatures.Creature? dealer,
        MegaCrit.Sts2.Core.Models.CardModel? cardSource)
    {
        if (_yukariPrevent != null && amount > 0m)
            amount = (decimal)_yukariPrevent.Invoke(null, new object?[] { target, amount, dealer, props, cardSource })!;
    }

    static void StubResourcePathTryLoad(Assembly asm)
    {
        if (asm.GetType("STS2RitsuLib.Utils.GodotResourcePath") is not { } grp) return;
        var falsePrefix = new HarmonyMethod(typeof(ModShim).GetMethod(nameof(ReturnFalse), BindingFlags.NonPublic | BindingFlags.Static));
        foreach (MethodInfo m in grp.GetMethods(BindingFlags.Public | BindingFlags.Static | BindingFlags.DeclaredOnly).Where(m => m.Name == "TryLoad"))
            H.Patch(m.IsGenericMethodDefinition ? m.MakeGenericMethod(typeof(Godot.Resource)) : m, prefix: falsePrefix);
    }

    static bool ReturnFalse(ref bool __result) { __result = false; return false; }

    static bool SkipVoidOrDefault() => false;
    static bool SkipTask(ref Task __result) { __result = Task.CompletedTask; return false; }
}
