using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rooms;
using shadowversebydmod.Scripts.Cards.CardInterface;
using shadowversebydmod.Scripts.Enchants;
using shadowversebydmod.Scripts.Hooks;

namespace Sts2Headless;

// Classify the public instruction ONCE as the selector opens. Leave the original
// Method, EnergyBudget, origin, options, min/max and cancel behavior intact.
// In particular, a zero-minimum grid must not become a forced forge.
internal enum Intent33 { None, Transform, Remove, Enchant, Upgrade, PermanentSuper, Copy, Add }

internal static class Selection33
{
    internal static SelectInfo? Describe(IReadOnlyList<CardModel> cards, SelectInfo? info)
    {
        if (cards.Count == 0 || info != null && !info.Method.StartsWith("FromDeck", StringComparison.Ordinal)
            && info.Method is not ("FromSimpleGrid" or "FromSimpleGridForRewards" or "FromChooseACardScreen")) return info;
        if (CombatManager.Instance.IsInProgress) return info;

        // DeckSuperEvolution.Select bypasses CardSelectCmd altogether, but keeps
        // the very same owner-scoped UI context open during the pending choice.
        // Do NOT call CanSelect here: the screen temporarily raises the level cap.
        if (info == null)
        {
            var first = cards[0];
            if (first.Pile?.Type != PileType.Deck || !SuperEvolvePreviewContext.IsActiveFor(first) ||
                !cards.All(c => c is ShadowverseCard { IsSuperEvolved: false } &&
                    c.Pile?.Type == PileType.Deck && c.Owner == first.Owner)) return null;
            return new SelectInfo(null, null, "FromDeckSuperEvolution", null)
                { Intent = Intent33.PermanentSuper };
        }

        // Standard deck commands also originate outside event rooms (relics,
        // shops and potions). An event-specific prompt is not required.
        if (RunSession.State?.CurrentRoom is not EventRoom room || AgentCardSelector.UsingPotion != null)
        {
            if (!cards.All(c => c.Pile?.Type == PileType.Deck)) return info;
            return info.Method switch
            {
                "FromDeckForEnchantment" when info.Enchantment != null => info with { Intent = Intent33.Enchant },
                "FromDeckForTransformation" => info with { Intent = Intent33.Transform },
                "FromDeckForRemoval" => info with { Intent = Intent33.Remove },
                "FromDeckGeneric" when info.Removal || info.PromptTable == "card_selection" && info.PromptKey == "TO_REMOVE"
                    => info with { Intent = Intent33.Remove },
                "FromDeckGeneric" when info.PromptTable == "card_selection" && info.PromptKey == "TO_TRANSFORM"
                    => info with { Intent = Intent33.Transform },
                _ => info
            };
        }
        string ev = room.CanonicalEvent.GetType().Name;
        string id = room.CanonicalEvent.Id.Entry;
        string? key = info.PromptKey;
        bool Specific(string suffix) => key == id + suffix;
        // FromDeckForRemoval delegates to FromDeckGeneric. Distinguish its
        // custom prompt from READ_LEDGER in the same event.
        var intent = info.Method switch
        {
            "FromDeckForTransformation" => Intent33.Transform,
            "FromDeckForRemoval" => Intent33.Remove,
            "FromDeckForEnchantment" => Intent33.Enchant,
            "FromDeckForUpgrade" => Intent33.Upgrade,
            "FromDeckGeneric" when info.Removal || key == "TO_REMOVE" => Intent33.Remove,
            "FromDeckGeneric" when info.PromptTable == "card_selection" && key == "TO_TRANSFORM" => Intent33.Transform,
            "FromDeckGeneric" when info.PromptTable == "relics" && key == "DOLLYS_MIRROR.selectionScreenPrompt" => Intent33.Copy,
            "FromSimpleGridForRewards" or "FromChooseACardScreen" => Intent33.Add,
            "FromDeckGeneric" => ev switch
            {
                "CarrionPerchRite" when Specific(".pages.ENDURE_SENTENCE.selectionScreenPrompt") => Intent33.Copy,
                "RelicTechnician" when Specific(".selectionScreenPrompt") => Intent33.Copy,
                "LegacySellCard" when Specific(".selectionScreenPrompt") => Intent33.Remove,
                "MadeToOrderFriend" when Specific(".selectionScreenPrompt") => Intent33.Transform,
                "RuinsOfElimination" when Specific(".pages.STRIP_CARD.selectionScreenPrompt") => Intent33.Remove,
                "RuinsOfElimination" when Specific(".pages.READ_LEDGER.selectionScreenPrompt") => Intent33.Transform,
                "WhiteCrucible" when Specific(".pages.PURIFY_TOXIN.selectionScreenPrompt") => Intent33.Transform,
                _ => Intent33.None
            },
            "FromSimpleGrid" => ev switch
            {
                "BeforeTheSixthToll" when Specific(".annihilationSelectionScreenPrompt") => Intent33.Enchant,
                "HeartbeatBehindTheDoor" when key == "TO_UPGRADE" => Intent33.Upgrade,
                "ScorchedGlacierRing" when Specific(".pages.SPAR.selectionScreenPrompt") => Intent33.Upgrade,
                "LegacyNaturalMachine" when Specific(".selection") => Intent33.Add,
                _ => Intent33.None
            },
            _ => Intent33.None
        };
        if (intent == Intent33.None ||
            (intent != Intent33.Add && !cards.All(c => c.Pile?.Type == PileType.Deck))) return info;
        if (intent == Intent33.Enchant && info.Method == "FromSimpleGrid")
            return info with { Intent = intent, Enchantment = ModelDb.Enchantment<IzudiaAnnihilation>(), Amount = 1 };
        // A second operation on the target or its replacement must not
        // change the primary task. In particular, these are not forge menus.
        bool delay = intent == Intent33.Remove && Pickup is MegaCrit.Sts2.Core.Models.Relics.PaelsTooth;
        bool upgrade = delay || intent == Intent33.Transform && (
            Pickup is MegaCrit.Sts2.Core.Models.Relics.Astrolabe ||
            ev == "RuinsOfElimination" && Specific(".pages.READ_LEDGER.selectionScreenPrompt"))
            || intent == Intent33.Enchant && (ev switch
            {
                "CarrionPerchRite" => Specific(".pages.UNDYING_BONE.selectionScreenPrompt"),
                "ClovenDiceCup" => Specific(".pages.HOLD_FAST.selectionScreenPrompt"),
                "DeadTriggerCorridor" => Specific(".pages.ENGRAVE_TRAJECTORY.selectionScreenPrompt"),
                "WhiteCrucible" => Specific(".pages.TEMPER_WRIST.selectionScreenPrompt"),
                _ => false
            });
        return info with { Intent = intent, UpgradeAfter = upgrade, ReturnLater = delay };
    }

    // The two special pickup effects call the standard selector synchronously
    // before their first await. Scope just that prefix to the calling thread,
    // restoring the prior state even on cancellation, auto-resolution or error.
    // Never infer the cause from inventory, min/max, event name or last choice.
    [ThreadStatic] internal static RelicModel? Pickup;

    internal static void Install(HarmonyLib.Harmony h)
    {
        foreach (var type in new[]{ typeof(MegaCrit.Sts2.Core.Models.Relics.PaelsTooth),
                                     typeof(MegaCrit.Sts2.Core.Models.Relics.Astrolabe) })
            h.Patch(type.GetMethod(nameof(RelicModel.AfterObtained), Type.EmptyTypes)!,
                prefix: GameCompat.Own(typeof(Selection33), nameof(OpenPickup)),
                finalizer: GameCompat.Own(typeof(Selection33), nameof(ClosePickup)));
    }

    static void OpenPickup(RelicModel __instance, out RelicModel? __state)
    {
        __state = Pickup;
        Pickup = __instance;
    }
    static void ClosePickup(RelicModel? __state)
    {
        Pickup = __state;
    }

    internal static CardModel? Preview(CardModel card, SelectInfo? info)
    {
        if (info?.Intent == Intent33.Enchant)
            return Enchant35.Preview(card, info, Enchant35.Event);
        if (info?.Intent == Intent33.PermanentSuper)
        {
            // Restore the real upgrade cap only for constructing this detached
            // preview, as the UI does. Otherwise +1 cards appear as +2.
            using (SuperEvolvePreviewContext.BeginPreview(card))
                return ShadowverseBridge.SuperEvolvedCopy(card);
        }
        if (info?.Intent == Intent33.Upgrade && info.Method == "FromSimpleGrid")
            return Observation.UpgradedCopy(card);
        return null;
    }
}

public sealed partial class Observation
{
    // A new preview points to its prompt. Existing previews still have owner
    // -1. Actors and PPO can thus preserve the pre-C33 sampling law, including
    // the distinction between a grid and a forge, without reading card IDs.
    int _previewPrompt33 = -1;
    List<(int start, int count)>? _previews33;

    void Prompt33(SelectInfo? info)
    {
        if (info == null || info.Intent == Intent33.None) return;
        _f[14] = info.Intent == Intent33.Add ? 0 : 1;
        _f[15] = 1 - _f[14];
        Array.Clear(_f, 0, 7);
        _x[0] = info.ReturnLater ? 1 : 0;
        _x[1] = info.UpgradeAfter ? 1 : 0;
        switch (info.Intent)
        {
            case Intent33.Transform: _f[0] = 1; break;
            case Intent33.Remove: _f[2] = 1; break;
            case Intent33.Enchant: _f[3] = 1; _f[19] = info.Amount; break;
            case Intent33.Upgrade: _f[5] = 1; break;
            // Reuse the general improvement feature AND mark the specific
            // permanent deck super-evolution. The combat command stays separate.
            case Intent33.PermanentSuper: _f[5] = _f[16] = 1; break;
            case Intent33.Copy: _f[17] = 1; break;
            case Intent33.Add: _f[18] = 1; break;
        }
        if (info.Intent is Intent33.PermanentSuper or Intent33.Enchant ||
            info.Intent == Intent33.Upgrade && info.Method == "FromSimpleGrid")
            _previewPrompt33 = NumTokens;
    }

    // The displayed relic is provided by the button, or the existing
    // RelicTrader hover decoder. Never call RNG-backed reward getters.
    void Option33(EventOption option, RelicModel? displayed)
    {
        if (option.IsLocked) return;
        // WithRelic can also describe a stake the player already owns.
        // It will not be re-acquired, even on a win. The random reward
        // beyond a stake has not been revealed and carries no picker flag.
        if (option.TextKey is "SHADOWVERSEBYDMOD-CLOVEN_DICE_CUP.pages.INITIAL.options.STAKE_RELIC"
            or "SHADOWVERSEBYDMOD_EVENT_CLOVEN_DICE_CUP.pages.INITIAL.options.STAKE_RELIC"
            or "SHADOWVERSEBYDMOD-UNKEI_ENDLESS_TABLE.pages.INITIAL.options.BET_RELIC"
            or "SHADOWVERSEBYDMOD_EVENT_UNKEI_ENDLESS_TABLE.pages.INITIAL.options.BET_RELIC") displayed = null;
        var effects = EventEffects33.Button(option.TextKey) | EventEffects33.Pickup(displayed);
        if (effects == OptionEffect33.None) return;
        // Leave 0..19, including RelicTrader's item ID, and the lethal
        // warning (22) untouched. The two non-picker operations must
        // never be mistaken for manual removal or single-card evolution.
        for (int k = 0; k < 7; k++) _y[k+1] = ((int)effects >> k) & 1;
        if ((effects & OptionEffect33.RemoveShown) != 0) _x[0] = 1;
        if ((effects & OptionEffect33.ReturnLater) != 0) _x[0] = -1;
        if ((effects & OptionEffect33.SuperAll) != 0) _x[1] = 1;
    }

    // Greedy and tempered action classes compare B by local reference. A
    // separate B for every physical copy would arbitrarily split identical
    // choices. Intern only EXACT public preview trees within this one prompt.
    // A, the real object selected, always keeps its own identity.
    void AddEventPreview33(CardModel preview)
    {
        int start = NumTokens;
        AddCard(preview, Zone.UpgradePreview);
        TI[start * TokInts + 3] = _previewPrompt33;
        int count = NumTokens - start;
        _previews33 ??= new();
        foreach (var old in _previews33)
        {
            if (old.count != count || !Equal(old.start)) continue;
            TI.RemoveRange(start * TokInts, count * TokInts);
            TF.RemoveRange(start * TokFeats29, count * TokFeats29);
            TP.RemoveRange(start * TokPriv, count * TokPriv);
            _index[preview] = old.start;
            return;
        }
        _previews33.Add((start, count));
        bool Equal(int other)
        {
            for (int i = 0; i < count * TokInts; ++i)
            {
                int a = TI[start * TokInts + i], b = TI[other * TokInts + i];
                if (i >= TokInts && i % TokInts == 3)
                {
                    if (a != start || b != other) return false;
                }
                else if (a != b) return false;
            }
            for (int i = 0; i < count * TokFeats29; ++i)
                if (BitConverter.SingleToInt32Bits(TF[start * TokFeats29 + i]) !=
                    BitConverter.SingleToInt32Bits(TF[other * TokFeats29 + i])) return false;
            for (int i = 0; i < count * TokPriv; ++i)
                if (TP[start * TokPriv + i] != 0 || TP[other * TokPriv + i] != 0) return false;
            return true;
        }
    }
}

[Flags]
internal enum OptionEffect33
{
    None = 0,
    Transform = 1,
    Remove = 2,
    Enchant = 4,
    Upgrade = 8,
    PermanentSuper = 16,
    Copy = 32,
    Add = 64,
    RemoveShown = 128,
    SuperAll = 256,
    ReturnLater = 512,
}

// Generated by map46.py from the verified event inventory. Alias handling
// is exact, including the mod's runtime SHADOWVERSEBYDMOD_EVENT_ prefix.
// No suffix tests: TRIAL's INNOCENT, for example, has two distinct meanings.
internal static class EventEffects33
{
    internal static OptionEffect33 Button(string key) => key switch
    {
        "AMALGAMATOR.pages.INITIAL.options.COMBINE_DEFENDS" => OptionEffect33.Remove,
        "AMALGAMATOR.pages.INITIAL.options.COMBINE_STRIKES" => OptionEffect33.Remove,
        "AROMA_OF_CHAOS.pages.INITIAL.options.LET_GO" => OptionEffect33.Transform,
        "AROMA_OF_CHAOS.pages.INITIAL.options.MAINTAIN_CONTROL" => OptionEffect33.Upgrade,
        "BRAIN_LEECH.pages.INITIAL.options.RIP" => OptionEffect33.Add,
        "BRAIN_LEECH.pages.INITIAL.options.SHARE_KNOWLEDGE" => OptionEffect33.Add,
        "COLORFUL_PHILOSOPHERS.pages.INITIAL.options.DEFECT" => OptionEffect33.Add,
        "COLORFUL_PHILOSOPHERS.pages.INITIAL.options.FOOL" => OptionEffect33.Add,
        "COLORFUL_PHILOSOPHERS.pages.INITIAL.options.IRONCLAD" => OptionEffect33.Add,
        "COLORFUL_PHILOSOPHERS.pages.INITIAL.options.NECROBINDER" => OptionEffect33.Add,
        "COLORFUL_PHILOSOPHERS.pages.INITIAL.options.REGENT" => OptionEffect33.Add,
        "COLORFUL_PHILOSOPHERS.pages.INITIAL.options.SILENT" => OptionEffect33.Add,
        "DOORS_OF_LIGHT_AND_DARK.pages.INITIAL.options.DARK" => OptionEffect33.Remove,
        "DOORS_OF_LIGHT_AND_DARK.pages.INITIAL.options.LIGHT" => OptionEffect33.Upgrade,
        "ENDLESS_CONVEYOR.pages.ALL.options.JELLY_LIVER" => OptionEffect33.Transform,
        "FIELD_OF_MAN_SIZED_HOLES.pages.INITIAL.options.ENTER_YOUR_HOLE" => OptionEffect33.Enchant,
        "FIELD_OF_MAN_SIZED_HOLES.pages.INITIAL.options.RESIST" => OptionEffect33.Remove,
        "GRAVE_OF_THE_FORGOTTEN.pages.INITIAL.options.CONFRONT" => OptionEffect33.Enchant,
        "LUMINOUS_CHOIR.pages.INITIAL.options.REACH_INTO_THE_FLESH" => OptionEffect33.Remove,
        "MORPHIC_GROVE.pages.INITIAL.options.GROUP" => OptionEffect33.Transform,
        "ROOM_FULL_OF_CHEESE.pages.INITIAL.options.GORGE" => OptionEffect33.Add,
        "SAPPHIRE_SEED.pages.INITIAL.options.EAT" => OptionEffect33.Upgrade,
        "SAPPHIRE_SEED.pages.INITIAL.options.PLANT" => OptionEffect33.Enchant,
        "SELF_HELP_BOOK.pages.INITIAL.options.READ_ENTIRE_BOOK" => OptionEffect33.Enchant,
        "SELF_HELP_BOOK.pages.INITIAL.options.READ_PASSAGE" => OptionEffect33.Enchant,
        "SELF_HELP_BOOK.pages.INITIAL.options.READ_THE_BACK" => OptionEffect33.Enchant,
        "SHADOWVERSEBYDMOD-ANCIENT_CRYSTAL.pages.INITIAL.options.RECEIVE_DARK_CRYSTAL" or
        "SHADOWVERSEBYDMOD_EVENT_ANCIENT_CRYSTAL.pages.INITIAL.options.RECEIVE_DARK_CRYSTAL" => OptionEffect33.Enchant,
        "SHADOWVERSEBYDMOD-ANCIENT_CRYSTAL.pages.INITIAL.options.RECEIVE_WARM_CRYSTAL" or
        "SHADOWVERSEBYDMOD_EVENT_ANCIENT_CRYSTAL.pages.INITIAL.options.RECEIVE_WARM_CRYSTAL" => OptionEffect33.Enchant,
        "SHADOWVERSEBYDMOD-BEFORE_THE_SIXTH_TOLL.pages.INITIAL.options.RING_THE_BELLS" or
        "SHADOWVERSEBYDMOD_EVENT_BEFORE_THE_SIXTH_TOLL.pages.INITIAL.options.RING_THE_BELLS" => OptionEffect33.Enchant,
        "SHADOWVERSEBYDMOD-BEFORE_THE_SIXTH_TOLL.pages.INITIAL.options.TAKE_THE_ARROW" or
        "SHADOWVERSEBYDMOD_EVENT_BEFORE_THE_SIXTH_TOLL.pages.INITIAL.options.TAKE_THE_ARROW" => OptionEffect33.Enchant,
        "SHADOWVERSEBYDMOD-BENEATH_FOUR_LANCES.pages.INITIAL.options.WALK_UNARMED" or
        "SHADOWVERSEBYDMOD_EVENT_BENEATH_FOUR_LANCES.pages.INITIAL.options.WALK_UNARMED" => OptionEffect33.Enchant,
        "SHADOWVERSEBYDMOD-CARRION_PERCH_RITE.pages.REANIMATE_RITE.options.SWIFT_SOUL" or
        "SHADOWVERSEBYDMOD_EVENT_CARRION_PERCH_RITE.pages.REANIMATE_RITE.options.SWIFT_SOUL" => OptionEffect33.Enchant,
        "SHADOWVERSEBYDMOD-CARRION_PERCH_RITE.pages.REANIMATE_RITE.options.UNDYING_BONE" or
        "SHADOWVERSEBYDMOD_EVENT_CARRION_PERCH_RITE.pages.REANIMATE_RITE.options.UNDYING_BONE" => OptionEffect33.Enchant | OptionEffect33.Upgrade,
        "SHADOWVERSEBYDMOD-CARRION_PERCH_RITE.pages.SINNER_JUDGMENT.options.ENDURE_SENTENCE" or
        "SHADOWVERSEBYDMOD_EVENT_CARRION_PERCH_RITE.pages.SINNER_JUDGMENT.options.ENDURE_SENTENCE" => OptionEffect33.Copy,
        "SHADOWVERSEBYDMOD-CAUSELESS_CYCLE.pages.INITIAL.options.CUT" or
        "SHADOWVERSEBYDMOD_EVENT_CAUSELESS_CYCLE.pages.INITIAL.options.CUT" => OptionEffect33.Remove,
        "SHADOWVERSEBYDMOD-CAUSELESS_CYCLE.pages.INITIAL.options.USE" or
        "SHADOWVERSEBYDMOD_EVENT_CAUSELESS_CYCLE.pages.INITIAL.options.USE" => OptionEffect33.Enchant,
        "SHADOWVERSEBYDMOD-CLOVEN_DICE_CUP.pages.INITIAL.options.HOLD_FAST" or
        "SHADOWVERSEBYDMOD_EVENT_CLOVEN_DICE_CUP.pages.INITIAL.options.HOLD_FAST" => OptionEffect33.Enchant | OptionEffect33.Upgrade,
        "SHADOWVERSEBYDMOD-CLUMSY_GILDED_LOOT.pages.INITIAL.options.TAKE_BLADE_NECKLACE" or
        "SHADOWVERSEBYDMOD_EVENT_CLUMSY_GILDED_LOOT.pages.INITIAL.options.TAKE_BLADE_NECKLACE" => OptionEffect33.Enchant,
        "SHADOWVERSEBYDMOD-CURTAIN_CALL_RUINS.pages.INITIAL.options.WRECK_BENCHES" or
        "SHADOWVERSEBYDMOD_EVENT_CURTAIN_CALL_RUINS.pages.INITIAL.options.WRECK_BENCHES" => OptionEffect33.Transform,
        "SHADOWVERSEBYDMOD-CURTAIN_OF_BLOSSOMS.pages.INITIAL.options.ACCEPT_METAMORPHOSIS" or
        "SHADOWVERSEBYDMOD_EVENT_CURTAIN_OF_BLOSSOMS.pages.INITIAL.options.ACCEPT_METAMORPHOSIS" => OptionEffect33.Transform,
        "SHADOWVERSEBYDMOD-CURTAIN_OF_BLOSSOMS.pages.RIDDLE.options.ACCEPT_REBIRTH" or
        "SHADOWVERSEBYDMOD_EVENT_CURTAIN_OF_BLOSSOMS.pages.RIDDLE.options.ACCEPT_REBIRTH" => OptionEffect33.PermanentSuper,
        "SHADOWVERSEBYDMOD-CURTAIN_OF_BLOSSOMS.pages.RIDDLE.options.GUESS_SAKURA" or
        "SHADOWVERSEBYDMOD_EVENT_CURTAIN_OF_BLOSSOMS.pages.RIDDLE.options.GUESS_SAKURA" => OptionEffect33.Enchant,
        "SHADOWVERSEBYDMOD-DEAD_TRIGGER_CORRIDOR.pages.CALIBRATE.options.ENGRAVE_TRAJECTORY" or
        "SHADOWVERSEBYDMOD_EVENT_DEAD_TRIGGER_CORRIDOR.pages.CALIBRATE.options.ENGRAVE_TRAJECTORY" => OptionEffect33.Enchant | OptionEffect33.Upgrade,
        "SHADOWVERSEBYDMOD-DEAD_TRIGGER_CORRIDOR.pages.CALIBRATE.options.TAKE_SPARE_CYLINDER" or
        "SHADOWVERSEBYDMOD_EVENT_DEAD_TRIGGER_CORRIDOR.pages.CALIBRATE.options.TAKE_SPARE_CYLINDER" => OptionEffect33.Enchant,
        "SHADOWVERSEBYDMOD-DEAD_TRIGGER_CORRIDOR.pages.INITIAL.options.STEP_ONTO_GRID" or
        "SHADOWVERSEBYDMOD_EVENT_DEAD_TRIGGER_CORRIDOR.pages.INITIAL.options.STEP_ONTO_GRID" => OptionEffect33.Enchant,
        "SHADOWVERSEBYDMOD-DEICIDE_INVESTIGATION_LOG.pages.ALL.options.PROCEED_TO_DETECTIVES" or
        "SHADOWVERSEBYDMOD_EVENT_DEICIDE_INVESTIGATION_LOG.pages.ALL.options.PROCEED_TO_DETECTIVES" => OptionEffect33.Add,
        "SHADOWVERSEBYDMOD-DEICIDE_INVESTIGATION_LOG.pages.CHOOSE_ANGEL.options.ANGEL_DYNAMES" or
        "SHADOWVERSEBYDMOD_EVENT_DEICIDE_INVESTIGATION_LOG.pages.CHOOSE_ANGEL.options.ANGEL_DYNAMES" => OptionEffect33.Add,
        "SHADOWVERSEBYDMOD-DEICIDE_INVESTIGATION_LOG.pages.CHOOSE_ANGEL.options.ANGEL_EXIAS" or
        "SHADOWVERSEBYDMOD_EVENT_DEICIDE_INVESTIGATION_LOG.pages.CHOOSE_ANGEL.options.ANGEL_EXIAS" => OptionEffect33.Add,
        "SHADOWVERSEBYDMOD-DEICIDE_INVESTIGATION_LOG.pages.CHOOSE_ANGEL.options.ANGEL_KYRIOS" or
        "SHADOWVERSEBYDMOD_EVENT_DEICIDE_INVESTIGATION_LOG.pages.CHOOSE_ANGEL.options.ANGEL_KYRIOS" => OptionEffect33.Add,
        "SHADOWVERSEBYDMOD-DEICIDE_INVESTIGATION_LOG.pages.CHOOSE_DETECTIVE.options.DETECTIVE_NOCTURNE" or
        "SHADOWVERSEBYDMOD_EVENT_DEICIDE_INVESTIGATION_LOG.pages.CHOOSE_DETECTIVE.options.DETECTIVE_NOCTURNE" => OptionEffect33.Add,
        "SHADOWVERSEBYDMOD-DEICIDE_INVESTIGATION_LOG.pages.CHOOSE_DETECTIVE.options.DETECTIVE_NOEINHOWELL" or
        "SHADOWVERSEBYDMOD_EVENT_DEICIDE_INVESTIGATION_LOG.pages.CHOOSE_DETECTIVE.options.DETECTIVE_NOEINHOWELL" => OptionEffect33.Add,
        "SHADOWVERSEBYDMOD-DEICIDE_INVESTIGATION_LOG.pages.CHOOSE_DETECTIVE.options.DETECTIVE_NOSCHE" or
        "SHADOWVERSEBYDMOD_EVENT_DEICIDE_INVESTIGATION_LOG.pages.CHOOSE_DETECTIVE.options.DETECTIVE_NOSCHE" => OptionEffect33.Add,
        "SHADOWVERSEBYDMOD-DEICIDE_INVESTIGATION_LOG.pages.INITIAL.options.START_INVESTIGATION" or
        "SHADOWVERSEBYDMOD_EVENT_DEICIDE_INVESTIGATION_LOG.pages.INITIAL.options.START_INVESTIGATION" => OptionEffect33.Add,
        "SHADOWVERSEBYDMOD-DESOLATE_GRAVE_MAGE.pages.INITIAL.options.FORGET" or
        "SHADOWVERSEBYDMOD_EVENT_DESOLATE_GRAVE_MAGE.pages.INITIAL.options.FORGET" => OptionEffect33.Remove,
        "SHADOWVERSEBYDMOD-DUET_OF_TRIALS.pages.INITIAL.options.CHOOSE_RULENYE" or
        "SHADOWVERSEBYDMOD_EVENT_DUET_OF_TRIALS.pages.INITIAL.options.CHOOSE_RULENYE" => OptionEffect33.Enchant,
        "SHADOWVERSEBYDMOD-DUET_OF_TRIALS.pages.INITIAL.options.CHOOSE_VALNAREIK" or
        "SHADOWVERSEBYDMOD_EVENT_DUET_OF_TRIALS.pages.INITIAL.options.CHOOSE_VALNAREIK" => OptionEffect33.Enchant,
        "SHADOWVERSEBYDMOD-EMPTY_BANQUET.pages.CRAVE.options.GENTLE_BITE" or
        "SHADOWVERSEBYDMOD_EVENT_EMPTY_BANQUET.pages.CRAVE.options.GENTLE_BITE" => OptionEffect33.Add,
        "SHADOWVERSEBYDMOD-EMPTY_BANQUET.pages.INITIAL.options.SIP" or
        "SHADOWVERSEBYDMOD_EVENT_EMPTY_BANQUET.pages.INITIAL.options.SIP" => OptionEffect33.Enchant,
        "SHADOWVERSEBYDMOD-FALLEN_LEAF_ARENA.pages.ESCALATE.options.LEARN_RHYTHM" or
        "SHADOWVERSEBYDMOD_EVENT_FALLEN_LEAF_ARENA.pages.ESCALATE.options.LEARN_RHYTHM" => OptionEffect33.Enchant,
        "SHADOWVERSEBYDMOD-FALLEN_LEAF_ARENA.pages.INITIAL.options.ACCEPT" or
        "SHADOWVERSEBYDMOD_EVENT_FALLEN_LEAF_ARENA.pages.INITIAL.options.ACCEPT" => OptionEffect33.Upgrade,
        "SHADOWVERSEBYDMOD-FOOTSTEPS_ONE_STEP_AHEAD.pages.INITIAL.options.STEP_INTO_OLD_ROAD" or
        "SHADOWVERSEBYDMOD_EVENT_FOOTSTEPS_ONE_STEP_AHEAD.pages.INITIAL.options.STEP_INTO_OLD_ROAD" => OptionEffect33.Add,
        "SHADOWVERSEBYDMOD-FORBIDDEN_SANCTUARY.pages.INITIAL.options.ARCHIVE" or
        "SHADOWVERSEBYDMOD_EVENT_FORBIDDEN_SANCTUARY.pages.INITIAL.options.ARCHIVE" => OptionEffect33.Add,
        "SHADOWVERSEBYDMOD-FOREST_WARDEN_TEACHING.pages.INITIAL.options.HONESTY" or
        "SHADOWVERSEBYDMOD_EVENT_FOREST_WARDEN_TEACHING.pages.INITIAL.options.HONESTY" => OptionEffect33.Transform,
        "SHADOWVERSEBYDMOD-GENTLE_JUDGMENT.pages.INITIAL.options.OBSERVE_HIM" or
        "SHADOWVERSEBYDMOD_EVENT_GENTLE_JUDGMENT.pages.INITIAL.options.OBSERVE_HIM" => OptionEffect33.Add,
        "SHADOWVERSEBYDMOD-HANGING_CAGE_GALLOWS.pages.INITIAL.options.BREAK_FIRST" or
        "SHADOWVERSEBYDMOD_EVENT_HANGING_CAGE_GALLOWS.pages.INITIAL.options.BREAK_FIRST" => OptionEffect33.Enchant,
        "SHADOWVERSEBYDMOD-HANGING_CAGE_GALLOWS.pages.INITIAL.options.SHATTER_ALL" or
        "SHADOWVERSEBYDMOD_EVENT_HANGING_CAGE_GALLOWS.pages.INITIAL.options.SHATTER_ALL" => OptionEffect33.Enchant,
        "SHADOWVERSEBYDMOD-HANGING_CAGE_GALLOWS.pages.THIRD_CAGE.options.BREAK_THIRD" or
        "SHADOWVERSEBYDMOD_EVENT_HANGING_CAGE_GALLOWS.pages.THIRD_CAGE.options.BREAK_THIRD" => OptionEffect33.Enchant,
        "SHADOWVERSEBYDMOD-HEARTBEAT_BEHIND_THE_DOOR.pages.INITIAL.options.HELP_SEAL_THE_DOOR" or
        "SHADOWVERSEBYDMOD_EVENT_HEARTBEAT_BEHIND_THE_DOOR.pages.INITIAL.options.HELP_SEAL_THE_DOOR" => OptionEffect33.Upgrade,
        "SHADOWVERSEBYDMOD-LEGACY_NATURAL_MACHINE.pages.INITIAL.options.RECEIVE_CARDS" or
        "SHADOWVERSEBYDMOD_EVENT_LEGACY_NATURAL_MACHINE.pages.INITIAL.options.RECEIVE_CARDS" => OptionEffect33.Add,
        "SHADOWVERSEBYDMOD-LEGACY_SELL_CARD.pages.CHOOSE.options.SELL" or
        "SHADOWVERSEBYDMOD_EVENT_LEGACY_SELL_CARD.pages.CHOOSE.options.SELL" => OptionEffect33.Remove,
        "SHADOWVERSEBYDMOD-MADE_TO_ORDER_FRIEND.pages.INITIAL.options.JOIN_CIRCLE" or
        "SHADOWVERSEBYDMOD_EVENT_MADE_TO_ORDER_FRIEND.pages.INITIAL.options.JOIN_CIRCLE" => OptionEffect33.Transform,
        "SHADOWVERSEBYDMOD-NURTURING_ELD_LANCE.pages.INITIAL.options.ACCEPT_BLESSING" or
        "SHADOWVERSEBYDMOD_EVENT_NURTURING_ELD_LANCE.pages.INITIAL.options.ACCEPT_BLESSING" => OptionEffect33.Remove,
        "SHADOWVERSEBYDMOD-PAGES_OF_THE_CALAMITIES.pages.CHOOSE_CALAMITY.options.CALAMITY_LAPINETTE" or
        "SHADOWVERSEBYDMOD_EVENT_PAGES_OF_THE_CALAMITIES.pages.CHOOSE_CALAMITY.options.CALAMITY_LAPINETTE" => OptionEffect33.Add,
        "SHADOWVERSEBYDMOD-PAGES_OF_THE_CALAMITIES.pages.CHOOSE_CALAMITY.options.CALAMITY_LEIZAUT" or
        "SHADOWVERSEBYDMOD_EVENT_PAGES_OF_THE_CALAMITIES.pages.CHOOSE_CALAMITY.options.CALAMITY_LEIZAUT" => OptionEffect33.Add,
        "SHADOWVERSEBYDMOD-PAGES_OF_THE_CALAMITIES.pages.CHOOSE_CALAMITY.options.CALAMITY_LINEAGE" or
        "SHADOWVERSEBYDMOD_EVENT_PAGES_OF_THE_CALAMITIES.pages.CHOOSE_CALAMITY.options.CALAMITY_LINEAGE" => OptionEffect33.Add,
        "SHADOWVERSEBYDMOD-PAGES_OF_THE_CALAMITIES.pages.INITIAL.options.CONTINUE_INVESTIGATION" or
        "SHADOWVERSEBYDMOD_EVENT_PAGES_OF_THE_CALAMITIES.pages.INITIAL.options.CONTINUE_INVESTIGATION" => OptionEffect33.Add,
        "SHADOWVERSEBYDMOD-PURE_HEART_LABORATORY.pages.ADMIRE_DOG.options.STUBBORN" or
        "SHADOWVERSEBYDMOD_EVENT_PURE_HEART_LABORATORY.pages.ADMIRE_DOG.options.STUBBORN" => OptionEffect33.Transform,
        "SHADOWVERSEBYDMOD-PURE_HEART_LABORATORY.pages.COOPERATE_INTRO.options.CONTINUE_COOPERATE" or
        "SHADOWVERSEBYDMOD_EVENT_PURE_HEART_LABORATORY.pages.COOPERATE_INTRO.options.CONTINUE_COOPERATE" => OptionEffect33.Upgrade,
        "SHADOWVERSEBYDMOD-PURE_HEART_LABORATORY.pages.INVITATION.options.COOPERATE" or
        "SHADOWVERSEBYDMOD_EVENT_PURE_HEART_LABORATORY.pages.INVITATION.options.COOPERATE" => OptionEffect33.Upgrade,
        "SHADOWVERSEBYDMOD-PURE_HEART_LABORATORY.pages.STUBBORN_INTRO.options.CONTINUE_STUBBORN_REVEAL" or
        "SHADOWVERSEBYDMOD_EVENT_PURE_HEART_LABORATORY.pages.STUBBORN_INTRO.options.CONTINUE_STUBBORN_REVEAL" => OptionEffect33.Transform,
        "SHADOWVERSEBYDMOD-PURE_HEART_LABORATORY.pages.STUBBORN_REVEAL.options.CONTINUE_STUBBORN_RESULT" or
        "SHADOWVERSEBYDMOD_EVENT_PURE_HEART_LABORATORY.pages.STUBBORN_REVEAL.options.CONTINUE_STUBBORN_RESULT" => OptionEffect33.Transform,
        "SHADOWVERSEBYDMOD-RELIC_TECHNICIAN.pages.INITIAL.options.LET_HER_CHOOSE" or
        "SHADOWVERSEBYDMOD_EVENT_RELIC_TECHNICIAN.pages.INITIAL.options.LET_HER_CHOOSE" => OptionEffect33.Transform,
        "SHADOWVERSEBYDMOD-RELIC_TECHNICIAN.pages.INITIAL.options.SHOW" or
        "SHADOWVERSEBYDMOD_EVENT_RELIC_TECHNICIAN.pages.INITIAL.options.SHOW" => OptionEffect33.Copy,
        "SHADOWVERSEBYDMOD-RIFT_WITCH.pages.FORESIGHT.options.PEER_DEEPER" or
        "SHADOWVERSEBYDMOD_EVENT_RIFT_WITCH.pages.FORESIGHT.options.PEER_DEEPER" => OptionEffect33.PermanentSuper | OptionEffect33.RemoveShown,
        "SHADOWVERSEBYDMOD-RIFT_WITCH.pages.INITIAL.options.FORESIGHT" or
        "SHADOWVERSEBYDMOD_EVENT_RIFT_WITCH.pages.INITIAL.options.FORESIGHT" => OptionEffect33.PermanentSuper | OptionEffect33.RemoveShown,
        "SHADOWVERSEBYDMOD-RIFT_WITCH.pages.INITIAL.options.REWRITE" or
        "SHADOWVERSEBYDMOD_EVENT_RIFT_WITCH.pages.INITIAL.options.REWRITE" => OptionEffect33.Transform,
        "SHADOWVERSEBYDMOD-RIFT_WITCH.pages.PEER_DEEPER.options.PEER_ABYSS" or
        "SHADOWVERSEBYDMOD_EVENT_RIFT_WITCH.pages.PEER_DEEPER.options.PEER_ABYSS" => OptionEffect33.SuperAll,
        "SHADOWVERSEBYDMOD-ROTTING_BLOSSOM_MOON.pages.INITIAL.options.CATCH_FAN" or
        "SHADOWVERSEBYDMOD_EVENT_ROTTING_BLOSSOM_MOON.pages.INITIAL.options.CATCH_FAN" => OptionEffect33.Enchant,
        "SHADOWVERSEBYDMOD-RUINS_OF_ELIMINATION.pages.GO_DEEPER.options.POUR_POTION" or
        "SHADOWVERSEBYDMOD_EVENT_RUINS_OF_ELIMINATION.pages.GO_DEEPER.options.POUR_POTION" => OptionEffect33.Enchant,
        "SHADOWVERSEBYDMOD-RUINS_OF_ELIMINATION.pages.GO_DEEPER.options.SHATTER_RELIC" or
        "SHADOWVERSEBYDMOD_EVENT_RUINS_OF_ELIMINATION.pages.GO_DEEPER.options.SHATTER_RELIC" => OptionEffect33.Enchant,
        "SHADOWVERSEBYDMOD-RUINS_OF_ELIMINATION.pages.GO_DEEPER.options.STRIP_CARD" or
        "SHADOWVERSEBYDMOD_EVENT_RUINS_OF_ELIMINATION.pages.GO_DEEPER.options.STRIP_CARD" => OptionEffect33.Remove,
        "SHADOWVERSEBYDMOD-RUINS_OF_ELIMINATION.pages.VENTURE_DEEPER.options.READ_LEDGER" or
        "SHADOWVERSEBYDMOD_EVENT_RUINS_OF_ELIMINATION.pages.VENTURE_DEEPER.options.READ_LEDGER" => OptionEffect33.Transform | OptionEffect33.Upgrade,
        "SHADOWVERSEBYDMOD-RUINS_OF_TRUTH.pages.GO_DEEPER.options.EXILE_CARD" or
        "SHADOWVERSEBYDMOD_EVENT_RUINS_OF_TRUTH.pages.GO_DEEPER.options.EXILE_CARD" => OptionEffect33.Remove,
        "SHADOWVERSEBYDMOD-RUINS_OF_TRUTH.pages.GO_DEEPER.options.EXILE_POTION" or
        "SHADOWVERSEBYDMOD_EVENT_RUINS_OF_TRUTH.pages.GO_DEEPER.options.EXILE_POTION" => OptionEffect33.Enchant,
        "SHADOWVERSEBYDMOD-SCORCHED_GLACIER_RING.pages.INITIAL.options.SPAR" or
        "SHADOWVERSEBYDMOD_EVENT_SCORCHED_GLACIER_RING.pages.INITIAL.options.SPAR" => OptionEffect33.Upgrade | OptionEffect33.Add,
        "SHADOWVERSEBYDMOD-SERPENTS_HALT.pages.INITIAL.options.LAY_DOWN_ARMS" or
        "SHADOWVERSEBYDMOD_EVENT_SERPENTS_HALT.pages.INITIAL.options.LAY_DOWN_ARMS" => OptionEffect33.Enchant,
        "SHADOWVERSEBYDMOD-SOLITARY_BLADE_STAGE.pages.INITIAL.options.ONE_STRIKE" or
        "SHADOWVERSEBYDMOD_EVENT_SOLITARY_BLADE_STAGE.pages.INITIAL.options.ONE_STRIKE" => OptionEffect33.Enchant,
        "SHADOWVERSEBYDMOD-SWEET_ABYSS.pages.INITIAL.options.APPROACH" or
        "SHADOWVERSEBYDMOD_EVENT_SWEET_ABYSS.pages.INITIAL.options.APPROACH" => OptionEffect33.Upgrade,
        "SHADOWVERSEBYDMOD-SWEET_ABYSS.pages.INITIAL.options.DRAW_SWORD" or
        "SHADOWVERSEBYDMOD_EVENT_SWEET_ABYSS.pages.INITIAL.options.DRAW_SWORD" => OptionEffect33.Remove | OptionEffect33.Add,
        "SHADOWVERSEBYDMOD-TIDAL_SLUMBER.pages.INITIAL.options.SCATTER_CARDS" or
        "SHADOWVERSEBYDMOD_EVENT_TIDAL_SLUMBER.pages.INITIAL.options.SCATTER_CARDS" => OptionEffect33.Enchant,
        "SHADOWVERSEBYDMOD-UNDER_THE_VERDANT_CANOPY.pages.INITIAL.options.BURN_OLD_LEDGER" or
        "SHADOWVERSEBYDMOD_EVENT_UNDER_THE_VERDANT_CANOPY.pages.INITIAL.options.BURN_OLD_LEDGER" => OptionEffect33.Enchant,
        "SHADOWVERSEBYDMOD-UNDER_THE_VERDANT_CANOPY.pages.INITIAL.options.ENDURE_WILT" or
        "SHADOWVERSEBYDMOD_EVENT_UNDER_THE_VERDANT_CANOPY.pages.INITIAL.options.ENDURE_WILT" => OptionEffect33.Enchant,
        "SHADOWVERSEBYDMOD-WHITE_CRUCIBLE.pages.CRUCIBLE.options.TEMPER_WRIST" or
        "SHADOWVERSEBYDMOD_EVENT_WHITE_CRUCIBLE.pages.CRUCIBLE.options.TEMPER_WRIST" => OptionEffect33.Enchant | OptionEffect33.Upgrade,
        "SHADOWVERSEBYDMOD-WHITE_CRUCIBLE.pages.INITIAL.options.PURIFY_TOXIN" or
        "SHADOWVERSEBYDMOD_EVENT_WHITE_CRUCIBLE.pages.INITIAL.options.PURIFY_TOXIN" => OptionEffect33.Transform,
        "SLIPPERY_BRIDGE.pages.INITIAL.options.OVERCOME" => OptionEffect33.RemoveShown,
        "SPIRALING_WHIRLPOOL.pages.INITIAL.options.OBSERVE" => OptionEffect33.Enchant,
        "SPIRIT_GRAFTER.pages.INITIAL.options.REJECTION" => OptionEffect33.Upgrade,
        "STONE_OF_ALL_TIME.pages.INITIAL.options.PUSH" => OptionEffect33.Enchant,
        "SYMBIOTE.pages.INITIAL.options.APPROACH" => OptionEffect33.Enchant,
        "SYMBIOTE.pages.INITIAL.options.KILL_WITH_FIRE" => OptionEffect33.Transform,
        "THE_FUTURE_OF_POTIONS.pages.INITIAL.options.POTION" => OptionEffect33.Add,
        "TINKER_TIME.pages.CHOOSE_CARD_TYPE.options.ATTACK" => OptionEffect33.Add,
        "TINKER_TIME.pages.CHOOSE_CARD_TYPE.options.POWER" => OptionEffect33.Add,
        "TINKER_TIME.pages.CHOOSE_CARD_TYPE.options.SKILL" => OptionEffect33.Add,
        "TINKER_TIME.pages.INITIAL.options.CHOOSE_CARD_TYPE" => OptionEffect33.Add,
        "TRIAL.pages.MERCHANT.options.INNOCENT" => OptionEffect33.Upgrade,
        "TRIAL.pages.NONDESCRIPT.options.GUILTY" => OptionEffect33.Add,
        "TRIAL.pages.NONDESCRIPT.options.INNOCENT" => OptionEffect33.Transform,
        "WATERLOGGED_SCRIPTORIUM.pages.INITIAL.options.PRICKLY_SPONGE" => OptionEffect33.Enchant,
        "WATERLOGGED_SCRIPTORIUM.pages.INITIAL.options.TENTACLE_QUILL" => OptionEffect33.Enchant,
        "WELLSPRING.pages.INITIAL.options.BATHE" => OptionEffect33.Remove,
        "WHISPERING_HOLLOW.pages.INITIAL.options.HUG" => OptionEffect33.Transform,
        "WOOD_CARVINGS.pages.INITIAL.options.BIRD" => OptionEffect33.Transform,
        "WOOD_CARVINGS.pages.INITIAL.options.SNAKE" => OptionEffect33.Enchant,
        "WOOD_CARVINGS.pages.INITIAL.options.TORUS" => OptionEffect33.Transform,
        "ZEN_WEAVER.pages.INITIAL.options.ARACHNID_ACUPUNCTURE" => OptionEffect33.Remove,
        "ZEN_WEAVER.pages.INITIAL.options.EMOTIONAL_AWARENESS" => OptionEffect33.Remove,
        _ => OptionEffect33.None
    };

    internal static OptionEffect33 Pickup(RelicModel? relic) => relic switch
    {
        MegaCrit.Sts2.Core.Models.Relics.Astrolabe => OptionEffect33.Transform | OptionEffect33.Upgrade,
        MegaCrit.Sts2.Core.Models.Relics.BiiigHug => OptionEffect33.Remove,
        MegaCrit.Sts2.Core.Models.Relics.Claws => OptionEffect33.Transform,
        MegaCrit.Sts2.Core.Models.Relics.DollysMirror => OptionEffect33.Copy,
        MegaCrit.Sts2.Core.Models.Relics.ElectricShrymp => OptionEffect33.Enchant,
        MegaCrit.Sts2.Core.Models.Relics.EmptyCage => OptionEffect33.Remove,
        MegaCrit.Sts2.Core.Models.Relics.GnarledHammer => OptionEffect33.Enchant,
        MegaCrit.Sts2.Core.Models.Relics.HeftyTablet => OptionEffect33.Add,
        MegaCrit.Sts2.Core.Models.Relics.Kifuda => OptionEffect33.Enchant,
        MegaCrit.Sts2.Core.Models.Relics.LeadPaperweight => OptionEffect33.Add,
        MegaCrit.Sts2.Core.Models.Relics.MassiveScroll => OptionEffect33.Add,
        MegaCrit.Sts2.Core.Models.Relics.NewLeaf => OptionEffect33.Transform,
        MegaCrit.Sts2.Core.Models.Relics.PaelsGrowth => OptionEffect33.Enchant,
        MegaCrit.Sts2.Core.Models.Relics.PaelsTooth => OptionEffect33.Remove | OptionEffect33.Upgrade | OptionEffect33.ReturnLater,
        MegaCrit.Sts2.Core.Models.Relics.Pomander => OptionEffect33.Upgrade,
        MegaCrit.Sts2.Core.Models.Relics.PrecariousShears => OptionEffect33.Remove,
        MegaCrit.Sts2.Core.Models.Relics.PreciseScissors => OptionEffect33.Remove,
        MegaCrit.Sts2.Core.Models.Relics.PreservedFog => OptionEffect33.Remove,
        MegaCrit.Sts2.Core.Models.Relics.PunchDagger => OptionEffect33.Enchant,
        MegaCrit.Sts2.Core.Models.Relics.RoyalStamp => OptionEffect33.Enchant,
        MegaCrit.Sts2.Core.Models.Relics.ScrollBoxes => OptionEffect33.Add,
        MegaCrit.Sts2.Core.Models.Relics.SeaGlass => OptionEffect33.Add,
        MegaCrit.Sts2.Core.Models.Relics.TriBoomerang => OptionEffect33.Enchant,
        MegaCrit.Sts2.Core.Models.Relics.YummyCookie => OptionEffect33.Upgrade,
        _ => OptionEffect33.None
    };
}
