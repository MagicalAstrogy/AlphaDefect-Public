using System.Reflection;
using System.Text;
using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MinionLib.Action;
using MinionLib.Component;
using MinionLib.Component.Interfaces;
using MinionLib.RightClick;
using MinionLib.RightClick.Easy;
using shadowversebydmod.Scripts.Capabilities.Common;
using shadowversebydmod.Scripts.CardArchetypes;
using shadowversebydmod.Scripts.Cards.CardInterface;
using shadowversebydmod.Scripts.Characters;
using shadowversebydmod.Scripts.Components.Accelerates;
using shadowversebydmod.Scripts.Components.Common;
using shadowversebydmod.Scripts.Components.Crystallizes;
using shadowversebydmod.Scripts.Components.Enhances;
using shadowversebydmod.Scripts.Components.Fusion;
using shadowversebydmod.Scripts.EvoPoint;
using shadowversebydmod.Scripts.Orbs.Amulets;
using shadowversebydmod.Scripts.Orbs.Amulets.Behavior;
using shadowversebydmod.Scripts.Powers;
using shadowversebydmod.Scripts.Settings;
using shadowversebydmod.Scripts.Utils;

namespace Sts2Headless;

/// <summary>
/// ShadowverseBydMod + MinionLib 专用桥接：
/// 1. 开局体系（CardArchetypes）配置与导出；
/// 2. 融合（Fusion）、进化（Evolve）、超进化（SuperEvolve）、护符启动（ClickAmulet）、右键遗物/能力/药水候选生成；
/// 3. 观测扩展（当前生效体系 ARCHETYPE:*、进化点/超进化点/连击统计、卡牌组件状态 CARDMOD:*、超进化预览）；
/// 4. 内容目录与词表扩展。
/// </summary>
public static class ShadowverseBridge
{
    public const string FusionPromptKey = "shadowversebydmod.FusionComponent.selectionScreenPrompt";

    public static readonly string[] ExtraCardModKeys =
    {
        "CARDMOD:SUPER_EVOLVED",
        "CARDMOD:ACCELERATE_ACTIVE",
        "CARDMOD:CRYSTALLIZE_ACTIVE",
        "CARDMOD:ENHANCE_ACTIVE",
        "CARDMOD:FUSED",
        "CARDMOD:COMBO_ACTIVE",
    };

    static readonly MethodInfo? VmTryEvolveTarget = AccessTools.Method(
        typeof(EvoPointViewModel), "TryEvolveTarget", new[] { typeof(bool), typeof(CardModel) });

    static readonly MethodInfo? CmdNormalEvolveCandidates = AccessTools.Method(
        typeof(EvoPointCmd), "GetNormalEvolveCandidates", new[] { typeof(Player), typeof(bool) });

    static readonly MethodInfo? CmdSuperEvolveCandidates = AccessTools.Method(
        typeof(EvoPointCmd), "GetSuperEvolveCandidates", new[] { typeof(Player) });

    static readonly MethodInfo? EnhanceResolveActiveCost = AccessTools.Method(
        typeof(Enhance), "ResolveActiveCost", new[] { typeof(CardModel) });

    static readonly Type? CrestPowerIface = typeof(EntryMarker).Assembly.GetType("shadowversebydmod.Scripts.Crest.CrestPowerInterface")
        ?? typeof(ShadowverseCard).Assembly.GetTypes().FirstOrDefault(t => t.IsInterface && t.Name.Contains("CrestPower"));

    static readonly Type? ActionQueueServiceType = typeof(ActionModel).Assembly.GetType("MinionLib.Action.CreatureActionQueueService");
    static readonly MethodInfo? ActionQueueServiceEnqueue = ActionQueueServiceType != null
        ? AccessTools.Method(ActionQueueServiceType, "TryEnqueue", new[] { typeof(ActionModel), typeof(Creature) })
        : null;

    static readonly Type? ActionThresholdType = typeof(ActionModel).Assembly.GetType("MinionLib.Action.CreatureActionQueueThreshold");
    static readonly MethodInfo? ActionThresholdIsExhausted = ActionThresholdType != null
        ? AccessTools.Method(ActionThresholdType, "IsExhausted", new[] { typeof(ActionModel) })
        : null;
    static readonly MethodInfo? ActionThresholdClear = ActionThresholdType != null
        ? AccessTools.Method(ActionThresholdType, "Clear", Type.EmptyTypes)
        : null;

    static readonly FieldInfo? MinionAttackTriggeredField = AccessTools.Field(typeof(MinionAttackAction), "hasTriggered");
    static readonly MethodInfo? GodwoodResolveEffective = AccessTools.Method(typeof(GodwoodStaffPower), "ResolveEffectiveInstance", new[] { typeof(Creature) });
    static readonly FieldInfo CreatureEntity = AccessTools.Field(typeof(NCreature), "<Entity>k__BackingField");
    static readonly FieldInfo ClickTriggers = AccessTools.Field(typeof(CompositeAmuletBehavior), "_clickTriggers");
    static readonly FieldInfo ResidentPolicy = AccessTools.Field(typeof(NacreheimAmuletBehavior), "_policy");
    static readonly FieldInfo PolicyReserved = AccessTools.Field(typeof(ClickPolicy), "_reservedThisTurn");
    static readonly FieldInfo PolicyQuotaKey = AccessTools.Field(typeof(ClickPolicy), "_ownerQuotaKey");
    static readonly FieldInfo PolicyLimit = AccessTools.Field(typeof(ClickPolicy), "_ownerLimit");
    static readonly MethodInfo AmuletProgress = AccessTools.Method(typeof(HavencraftAmuletHelper), "GetProgress");

    public static int GetMaxHandSize(Player player) => STS2RitsuLib.Combat.HandSize.MaxHandSizeCalculator.Calculate(player);

    sealed class EntryMarker { }

    public static void ResetBeforeNewRun()
    {
        try { ActionThresholdClear?.Invoke(null, null); } catch { }
    }

    /// <summary>妖精角色的规范 ID（ModelDb 初始化后可查；支持 "FORESTCRAFT" 简写映射）。</summary>
    public static string ForestcraftId =>
        ModelDb.AllCharacters.FirstOrDefault(c => c.GetType() == typeof(ForestcraftCharacter))?.Id.Entry
        ?? "SHADOWVERSEBYDMOD-FORESTCRAFT_CHARACTER";

    public static CharacterModel ResolveCharacter(string characterId)
    {
        if (string.Equals(characterId, "FORESTCRAFT", StringComparison.OrdinalIgnoreCase))
            return ModelDb.AllCharacters.First(c => c.GetType() == typeof(ForestcraftCharacter));
        return ModelDb.AllCharacters.First(c => string.Equals(c.Id.Entry, characterId, StringComparison.OrdinalIgnoreCase));
    }

    // A formal C32 worker uses the mod's normal pool resolver. Training
    // and all legacy snapshots retain the full pool. Check the same setting
    // again on restore so no capped/full snapshot can cross the boundary.
    static bool FullPool32(Player me) => me.Character is not ForestcraftCharacter ||
        (Environment.GetEnvironmentVariable("FORESTCRAFT_POOL_MODE") switch {
            null or "full" => true,
            "native-80" => false,
            _ => throw new InvalidDataException("Unexpected Forestcraft pool mode")
        });

    static void RequireExamGroup32(Player me, IReadOnlyList<string> selected)
    {
        if (!FullPool32(me) && (selected.Count != 4 || selected.Distinct(StringComparer.Ordinal).Count() != 4 ||
            !selected.Any(id => id is "combo" or "fairy" or "condemned" or "utopia" or "machina" or "wood")))
            throw new InvalidDataException("Ineligible Forestcraft evaluation combination");
    }

    /// <summary>Use AllSelected and nostalgic cards in both pool modes.</summary>
    public static void ApplyRunArchetypes(RunState state, Player player, IReadOnlyList<string>? archetypes)
    {
        if (!CardArchetypeCatalog.TryGet(player.Character.CardPool, out var def) || !def.IsReady) return;
        IReadOnlyList<string> selected;
        if (archetypes is { Count: > 0 })
        {
            selected = archetypes;
        }
        else
        {
            var rng = new MegaCrit.Sts2.Core.Random.Rng(state.Rng.Seed, "headless_archetype_default");
            var all = def.GetSelectableArchetypes(nostalgicCardsEnabled: true)
                .Select(a => a.Id)
                .OrderBy(id => id, StringComparer.Ordinal)
                .ToList();
            int req = def.GetRequiredSelectionCount(nostalgicCardsEnabled: true);
            var picked = new List<string>(req);
            while (picked.Count < req && all.Count > 0)
            {
                int idx = rng.NextInt(all.Count);
                picked.Add(all[idx]);
                all.RemoveAt(idx);
            }
            selected = picked;
        }
        RequireExamGroup32(player, selected);
        ShadowverseBydRunSettings.SetSelectedArchetypeIds(
            state,
            player,
            selected,
            nostalgicCardsEnabled: true,
            fullCardPoolEnabled: FullPool32(player),
            activationMode: CardArchetypeActivationMode.AllSelected);
    }

    static readonly FieldInfo ArchetypeSlot = AccessTools.Field(typeof(ShadowverseBydRunSettings), "_archetypeSelections");
    static STS2RitsuLib.RunData.PlayerRunSavedData<CardArchetypePlayerRunData> RunSelections =>
        (STS2RitsuLib.RunData.PlayerRunSavedData<CardArchetypePlayerRunData>?)ArchetypeSlot.GetValue(null)
        ?? throw new InvalidOperationException("Shadowverse archetype run data has not been registered");

    internal static CardArchetypePlayerRunData? CapturePool(RunState state, Player me)
    {
        if (!CardArchetypeCatalog.IsManagedPool(me.Character.CardPool)) return null;
        if (!RunSelections.TryGet(state, me.NetId, out var data))
            throw new InvalidOperationException("Missing archetype selection for " + me.Character.Id);
        if (data.ResolvedAvailableCardIds.Count == 0)
        {
            var pool = CardArchetypeSelection.BuildRunPool(me.Character.CardPool, data.SelectedArchetypeIds,
                data.NostalgicCardsEnabled, ((IRunState)state).CardMultiplayerConstraint, state.Rng.Seed, me.NetId,
                data.CharacterId, data.FullCardPoolEnabled, data.ActivationMode);
            CardArchetypeSelection.StoreResolvedRunPool(data, pool);
            RunSelections.Set(state, me.NetId, data);
        }
        return data;
    }

    internal static void RestorePool(RunState state, Player me, CardArchetypePlayerRunData data)
    {
        RequireExamGroup32(me, data.SelectedArchetypeIds);
        if (data.CharacterId != me.Character.Id.Entry || data.FullCardPoolEnabled != FullPool32(me) || !data.NostalgicCardsEnabled
            || data.ActivationMode != CardArchetypeActivationMode.AllSelected
            || !CardArchetypeSelection.IsResolvedPoolChecksumValid(data)
            || !CardArchetypeSelection.TryBuildResolvedRunPool(me.Character.CardPool, data, out _))
            throw new InvalidDataException("Invalid archetype pool or checksum for " + me.Character.Id);
        RunSelections.Set(state, me.NetId, data);
    }

    public static string ArchetypeKey(string poolEntry, string archetypeId) => $"ARCHETYPE:{poolEntry}.{archetypeId}";

    /// <summary>词表应包含的全部额外键（所有职业的全部体系键 + Shadowverse 卡牌状态键）。</summary>
    public static IEnumerable<string> AllExtraVocabKeys()
    {
        foreach (string k in ExtraCardModKeys) yield return k;
        foreach (var poolModel in ModelDb.AllCardPools)
        {
            if (!CardArchetypeCatalog.TryGet(poolModel, out var def)) continue;
            yield return ArchetypeKey(poolModel.Id.Entry, def.Common.Id);
            foreach (var arch in def.Archetypes)
                yield return ArchetypeKey(poolModel.Id.Entry, arch.Id);
        }
    }

    /// <summary>卡牌在 CardArchetypeCatalog 中所属的体系 ID 列表（供 catalog.json 导出，使 Python 课程精确对齐）。</summary>
    public static List<string>? GetCardArchetypes(CardModel card, out bool isNostalgic, CardPoolModel? pool = null)
    {
        isNostalgic = false;
        try { pool ??= card.Pool; } catch { }
        if (pool == null || !CardArchetypeCatalog.TryGet(pool, out var def)) return null;
        var t = card.GetType();
        isNostalgic = def.NostalgicCardTypes.Contains(t);
        var list = new List<string>();
        if (def.Common.CardTypes.Contains(t)) list.Add(def.Common.Id);
        foreach (var arch in def.Archetypes)
            if (arch.CardTypes.Contains(t))
                list.Add(arch.Id);
        return list;
    }

    /// <summary>超进化预览副本（同升级预览，克隆后调用 ApplySuperEvolvePreviewState，不触发副作用）。</summary>
    public static CardModel? SuperEvolvedCopy(CardModel c)
    {
        try
        {
            if (c is not ShadowverseCard { IsSuperEvolved: false }) return null;
            var copy = (ShadowverseCard)c.ClonePreservingMutability();
            copy.ApplySuperEvolvePreviewState();
            return copy;
        }
        catch { return null; }
    }

    /// <summary>向战斗决策追加融合、进化、超进化、护符启动及右键模型动作。</summary>
    public static void AddCombatActions(RunSession session, Decision d, Player me, PlayerCombatState pcs, ICombatState cs)
    {
        // 1. 手牌右键（融合等）
        foreach (CardModel c in PileType.Hand.GetPile(me).Cards)
        {
            if (c is not IEasyRightClickableModel rc) continue;
            var ctx = new RightClickContext(me, c);
            bool ok = false;
            try { ok = rc.CanHandleRightClickLocal(ctx); } catch { }
            if (!ok || session.CancelledFusions.Contains(c)) continue;
            var card = c;
            bool hasFusion = c is IComponentsCardModel icm && icm.Components.OfType<FusionComponent>().Any();
            d.Add(ActionKind.FuseCard, $"融合 {c.Id.Entry}", () =>
            {
                session.Selector.DispatchingFusion = hasFusion ? card : null;
                try { RightClickDispatcher.TryDispatch(new RightClickContext(me, card)); }
                finally { session.Selector.DispatchingFusion = null; }
            }, a: c);
        }

        // 2. 进化 / 超进化（通过 EvoPointViewModel.TryEvolveTarget 单步直达目标手牌，不额外弹二次选牌）
        if (EvoPointViewModel.Instance is { } vm && VmTryEvolveTarget != null)
        {
            if ( safeIsLocalValid(vm, false) && CmdNormalEvolveCandidates?.Invoke(null, new object[] { me, vm.LocalRemainingEvo <= 0 }) is IReadOnlyList<CardModel> normCands)
            {
                foreach (var c in normCands)
                {
                    var target = c;
                    d.Add(ActionKind.EvolveCard, $"进化 {c.Id.Entry}",
                        () => VmTryEvolveTarget.Invoke(vm, new object[] { false, target }),
                        a: c, b: Observation.UpgradedCopy(c));
                }
            }
            if (safeIsLocalValid(vm, true) && CmdSuperEvolveCandidates?.Invoke(null, new object[] { me }) is IReadOnlyList<CardModel> superCands)
            {
                foreach (var c in superCands)
                {
                    var target = c;
                    d.Add(ActionKind.SuperEvolveCard, $"超进化 {c.Id.Entry}",
                        () => VmTryEvolveTarget.Invoke(vm, new object[] { true, target }),
                        a: c, b: SuperEvolvedCopy(c));
                }
            }
        }

        foreach (var orb in pcs.OrbQueue.Orbs.OfType<AmuletOrbModel>())
        {
            if (!CanClickAmulet(orb, me)) continue;
            string name = orb.SourceCard?.Id.Entry ?? orb.Id.Entry;
            d.Add(ActionKind.ClickAmulet, $"启动护符 {name}", () => orb.OnClick(me),
                a: orb, b: orb.DisplaySourceCard ?? orb.SourceCard);
        }

        // 4. 右键遗物 / 能力 / 药水（MinionLib 通用右键扩展）
        foreach (var r in me.Relics)
        {
            if (r is not IEasyRightClickableModel rc) continue;
            bool ok = false;
            try { ok = rc.CanHandleRightClickLocal(new RightClickContext(me, r)); } catch { }
            if (!ok) continue;
            var relic = r;
            d.Add(ActionKind.RightClickRelic, $"右键遗物 {r.Id.Entry}", () => RightClickDispatcher.TryDispatch(new RightClickContext(me, relic)), a: r);
        }
        foreach (var cr in cs.Creatures.Where(x => x.IsAlive))
        {
            foreach (var pw in cr.Powers)
            {
                // The two creature references identify the actor and its optional target.
                void AddPower(string label, Func<Task> execute, Creature? target = null) =>
                    d.Add(ActionKind.RightClickPower, label, execute, cr, target, Vocab.Model(pw),
                        pw.Amount, cr.Powers.TakeWhile(p => !ReferenceEquals(p, pw)).Count(p => p.Id == pw.Id), cr.CombatId ?? 0);

                if (pw is IEasyRightClickableModel rc)
                {
                    bool ok = false;
                    try { ok = rc.CanHandleRightClickLocal(new RightClickContext(me, pw)); } catch { }
                    if (ok)
                    {
                        var power = pw;
                        AddPower($"右键能力 {pw.Id.Entry}", () =>
                        {
                            RightClickDispatcher.TryDispatch(new RightClickContext(me, power));
                            return Task.CompletedTask;
                        });
                    }
                }
                if (pw is ActionModel act && (cr.Player == me || cr.PetOwner == me) && cr.CombatId != null && ActionQueueServiceEnqueue != null)
                {
                    if (ActionThresholdIsExhausted?.Invoke(null, [act]) is not true && act.CanAct(cs))
                    {
                        void AddMinionAction(Creature? target)
                        {
                            var label = $"发动能力 {pw.Id.Entry}" + (target == null ? "" : $" -> {target.Monster?.Id.Entry ?? target.Name}");
                            AddPower(label, () =>
                            {
                                ActionQueueServiceEnqueue.Invoke(null, [act, target]);
                                return Task.CompletedTask;
                            }, target);
                        }
                        if (act.TargetType == TargetType.None) AddMinionAction(null);
                        else
                        {
                            var valid = act.GetValidTargets(cs).Where(t => t.Side == cr.Side || t.IsHittable);
                            if (act.TargetType.IsSingleTarget())
                                foreach (var target in valid) AddMinionAction(target);
                            else if (valid.Any()) AddMinionAction(null);
                        }
                    }
                }
                if (pw is AbstractActPower actPw && cr.Player == me && cr.CombatId != null
                    && CombatManager.Instance.IsInProgress && !CombatManager.Instance.PlayerActionsDisabled
                    && CanActivate(actPw, me, pcs))
                {
                    AddPower($"启动能力 {pw.Id.Entry}", () =>
                    {
                        var node = FakeUi.Create<NCreature>();
                        CreatureEntity.SetValue(node, cr);
                        return actPw.OnClick(node);
                    });
                }
            }
        }
        foreach (var p in me.Potions)
        {
            if (p is not IEasyRightClickableModel rc) continue;
            bool ok = false;
            try { ok = rc.CanHandleRightClickLocal(new RightClickContext(me, p)); } catch { }
            if (!ok) continue;
            var pot = p;
            d.Add(ActionKind.RightClickPotion, $"右键药水 {p.Id.Entry}", () => RightClickDispatcher.TryDispatch(new RightClickContext(me, pot)), a: p);
        }
    }

    // Act powers share several implementations of per-turn counters. Read their
    // backing state only; all reservations and effect execution belong to OnClick.
    const BindingFlags InstanceFields = BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public;
    static int RemainingActs(AbstractActPower power)
    {
        var type = power.GetType();
        if (type.GetField("_activationPending", InstanceFields)?.GetValue(power) is true) return 0;
        var counter = type.GetField("_remainingActivationsThisTurn", InstanceFields)
            ?? type.GetField("_remainingActivations", InstanceFields)
            ?? type.GetField("hasTriggered", InstanceFields)
            ?? type.GetField("<TurnActivateCount>k__BackingField", InstanceFields)
            ?? type.GetField("<RemainingActivationsThisTurn>k__BackingField", InstanceFields);
        int pending = (int?)type.GetField("_pendingActivations", InstanceFields)?.GetValue(power) ?? 0;
        return ((int?)counter?.GetValue(power) ?? int.MaxValue) - pending;
    }

    static readonly MethodInfo ShinraOptions = AccessTools.Method(typeof(ShinraAllSeeingSixInscriptionsPower), "HasAvailableActOption");
    static readonly Func<CardModel, bool> CanEnhance = AccessTools.Method(typeof(InstituteOfTruthPower), "CanEnhance").CreateDelegate<Func<CardModel, bool>>();

    static bool CanActivate(AbstractActPower power, Player player, PlayerCombatState pcs)
    {
        if (RemainingActs(power) <= 0) return false;
        return power switch
        {
            VesselSealPower => power.Amount > 0 && pcs.Energy >= 3,
            ShadowcryptMemorialPower or WastelandOfDestructionPower or ArtifactCatapultPower or FanOfOtohimePower => pcs.Energy >= 1,
            RaioEliminationManifestPower => pcs.Energy >= 2,
            EncroachedWorldPower => false, // requires a living teammate in another player slot
            CastleOfEntwiningPower or LairOfUsurpationPower => power.Amount > 0,
            EarthSigilPower => power.Amount > 0 && pcs.Hand.Cards.Count > 0 && player.Creature.GetPower<EarthSigilPower>() == power,
            GodwoodStaffPower => ReferenceEquals(GodwoodResolveEffective!.Invoke(null, [power.Owner]), power) && pcs.DiscardPile.Cards.Count > 0,
            LambentCairnPower => power.Amount > 0 && pcs.Hand.Cards.Any(BaseCombatStatBonusCapability.CanApply),
            InstituteOfTruthPower => pcs.Hand.Cards.Any(CanEnhance),
            ShinraAllSeeingSixInscriptionsPower => (bool)ShinraOptions.Invoke(power, null)!,
            _ => true
        };
    }

    static bool safeIsLocalValid(EvoPointViewModel vm, bool isSuper)
    {
        try { return vm.IsLocalValid(isSuper); }
        catch { return false; }
    }

    static bool CanClickAmulet(AmuletOrbModel orb, Player me)
    {
        if (orb.SourceCard == null || !ReferenceEquals(orb.Owner, me) || !me.Creature.IsAlive
            || me.Creature.CombatState is not { CurrentSide: CombatSide.Player } combat
            || !CombatManager.Instance.IsInProgress || CombatManager.Instance.PlayerActionsDisabled
            || me.PlayerCombatState?.Phase != PlayerTurnPhase.Play) return false;
        IEnumerable<ClickPolicy> policies;
        if (orb.Behavior is CompositeAmuletBehavior composite)
            policies = ((IReadOnlyList<AmuletClickTrigger>)ClickTriggers.GetValue(composite)!).Select(t => t.Policy);
        else if (orb.Behavior is NacreheimAmuletBehavior resident && resident.Count > 0 && !orb.State.HasTriggered
            && ReferenceEquals(orb.SourceCard.Owner, me) && EvidenceHelper.CanSpend(me, 1))
            policies = [(ClickPolicy)ResidentPolicy.GetValue(resident)!];
        else return false;

        int count = 0, extraNeeded = 0;
        foreach (var policy in policies)
        {
            if (!policy.CanPay(me)) return false;
            int limit = ((Func<Player, int>?)PolicyLimit.GetValue(policy))?.Invoke(me) ?? policy.UsesPerTurn;
            int used = PolicyQuotaKey.GetValue(policy) is string key ? OwnerTurnQuota.GetUsed(me, key) : 0;
            if (limit > 0 && used + (int)PolicyReserved.GetValue(policy)! >= limit) extraNeeded++;
            count++;
        }
        if (extraNeeded == 0) return count > 0;
        // The public extra-act getter syncs the turn (and writes counters).
        // A stale ledger means zero available extra uses in the current turn.
        var progress = AmuletProgress.Invoke(null, [me, false]);
        if (progress == null) return false;
        var type = progress.GetType();
        return Equals(type.GetProperty("ActRoundNumber")!.GetValue(progress), combat.RoundNumber)
            && Equals(type.GetProperty("ActSide")!.GetValue(progress), combat.CurrentSide)
            && (int)type.GetProperty("ExtraActsRemainingThisTurn")!.GetValue(progress)! >= extraNeeded;
    }

    /// <summary>防死循环签名补充：包含超进化、融合计数、剩余 EP/SEP/进化次数、护符倒数与友方随从生命。</summary>
    public static string LoopStateSuffix(Player me, PlayerCombatState pcs, ICombatState cs)
    {
        var sb = new StringBuilder(96);
        foreach (var c in pcs.Hand.Cards.OrderBy(x => x.Id.Entry, StringComparer.Ordinal))
        {
            if (c is ShadowverseCard { IsSuperEvolved: true }) sb.Append("|SE:").Append(c.Id.Entry);
            if (c is IComponentsCardModel icm)
                foreach (var fc in icm.Components.OfType<FusionComponent>())
                    if (fc.FusedCount > 0 || fc.HasFusedThisTurn)
                        sb.Append("|FU:").Append(c.Id.Entry).Append(':').Append(fc.FusedCount).Append(':').Append(fc.HasFusedThisTurn ? 1 : 0);
        }
        if (EvoPointState.Instance is { } ep)
            sb.Append("|EP:").Append(ep.GetRemainingEvo(me.NetId)).Append(',').Append(ep.GetRemainingSuperEvo(me.NetId)).Append(',').Append(ep.GetRemainingUsesThisTurn(me.NetId));
        foreach (var o in pcs.OrbQueue.Orbs)
            sb.Append("|ORB:").Append(o.Id.Entry).Append(':').Append((int)o.PassiveVal);
        foreach (var ally in cs.Creatures.Where(x => !x.IsPlayer && x.Side == me.Creature.Side && x.IsAlive))
        {
            sb.Append("|ALLY:").Append(ally.Monster?.Id.Entry).Append(':').Append(ally.CurrentHp).Append('+').Append(ally.Block);
            foreach (var ap in ally.Powers)
            {
                sb.Append(':').Append(ap.Id.Entry).Append('=').Append(ap.Amount);
                if (ap is MinionAttackAction maa && MinionAttackTriggeredField?.GetValue(maa) is true)
                    sb.Append('!');
            }
        }
        foreach (var act in me.Creature.Powers.OfType<AbstractActPower>())
            sb.Append("|ACT:").Append(act.Id.Entry).Append(':').Append(RemainingActs(act));
        return sb.ToString();
    }

    /// <summary>获取当前局激活的体系键列表（局内局外通用，挂在全局记录上）。</summary>
    public static IReadOnlyList<string> ActiveArchetypeKeys(RunState s, Player me)
    {
        try
        {
            var pool = me.Character.CardPool;
            if (!CardArchetypeCatalog.IsManagedPool(pool)) return Array.Empty<string>();
            var ids = ShadowverseBydRunSettings.GetSelectedArchetypeIds(s, me);
            var res = new List<string>(ids.Count);
            foreach (string id in ids) res.Add(ArchetypeKey(pool.Id.Entry, id));
            return res;
        }
        catch { return Array.Empty<string>(); }
    }

    /// <summary>提取玩家当前的进化点、超进化点、本回合剩余进化次数、连击数、友方随从与护符/纹章计数。</summary>
    public static bool TryGetCombatStats(ICombatState cs, Player me, out float ep, out float sep, out float evoUses,
        out float combo, out float allies, out float allyHp, out float amulets, out float crests)
    {
        ep = sep = evoUses = combo = allies = allyHp = amulets = crests = 0;
        try
        {
            bool isSv = me.Character.GetType().Assembly == typeof(ShadowverseCard).Assembly || EvoPointState.Instance != null;
            if (!isSv) return false;
            if (EvoPointState.Instance is { } st)
            {
                ep = st.GetRemainingEvo(me.NetId);
                sep = st.GetRemainingSuperEvo(me.NetId);
                evoUses = st.GetRemainingUsesThisTurn(me.NetId);
            }
            combo = me.Creature.GetPower<ComboPower>()?.Amount ?? 0;
            foreach (var c in cs.Creatures)
                if (!c.IsPlayer && c.Side == me.Creature.Side && c.IsAlive)
                {
                    allies++;
                    allyHp += c.CurrentHp + c.Block;
                }
            if (me.PlayerCombatState is { } pcs)
                amulets = pcs.OrbQueue.Orbs.OfType<AmuletOrbModel>().Count();
            if (CrestPowerIface != null)
                crests = me.Creature.Powers.Count(p => CrestPowerIface.IsInstanceOfType(p));
            return true;
        }
        catch { return false; }
    }

    /// <summary>提取单张卡牌上的 Shadowverse 组件动态状态（超进化、激奏、结晶、爆能、融合、连击）。</summary>
    public static IEnumerable<(string Key, float F0, float F2, float F4, float F5, float F6)> GetCardModStates(CardModel c, bool inHand)
    {
        if (c is ShadowverseCard { IsSuperEvolved: true } sv)
            yield return ("CARDMOD:SUPER_EVOLVED", 1f, 0f, sv.CombatBonusDamage, sv.CombatBonusBlock, 0f);
        if (c is not IComponentsCardModel icm) yield break;
        bool hasEnhance = false;
        foreach (var comp in icm.Components)
        {
            if (comp is Enhance) hasEnhance = true;
            switch (comp)
            {
                case Accelerate { IsActive: true } acc:
                    yield return ("CARDMOD:ACCELERATE_ACTIVE", acc.Cost, 0f, 0f, 0f, 1f);
                    break;
                case Crystallize crys when crys.IsActive || crys.IsResolving:
                    yield return ("CARDMOD:CRYSTALLIZE_ACTIVE", crys.Cost, 0f, 0f, 0f, 1f);
                    break;
                case FusionComponent fus when fus.FusedCount > 0 || fus.HasFusedThisTurn:
                    yield return ("CARDMOD:FUSED", fus.FusedCount, fus.MaxCardsToFuse, 0f, 0f, fus.HasFusedThisTurn ? 1f : 0f);
                    break;
                case Combo { HasThreshold: true } cb when inHand:
                    yield return ("CARDMOD:COMBO_ACTIVE", cb.Value, cb.CurrentAmount, 0f, 0f, cb.CheckCombo() ? 1f : 0f);
                    break;
            }
        }
        // ResolveActiveCost temporarily suppresses enhance and recomputes the full
        // energy cost. No component can contribute when this card has no Enhance.
        if (inHand && EnhanceResolveActiveCost != null && (hasEnhance || !RunnerOptimizations.Enabled))
        {
            int? activeEnhance = null;
            try { activeEnhance = EnhanceResolveActiveCost.Invoke(null, new object[] { c }) as int?; } catch { }
            if (activeEnhance is { } ec)
                yield return ("CARDMOD:ENHANCE_ACTIVE", ec, 0f, 0f, 0f, 1f);
        }
    }
}
