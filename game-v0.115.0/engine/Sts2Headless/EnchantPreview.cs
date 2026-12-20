using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Enchantments;
using MegaCrit.Sts2.Core.Rooms;
using shadowversebydmod.Scripts.Enchants;
using STS2RitsuLib.Models.Capabilities;
using shadowversebydmod.Scripts.Capabilities.Common;
using SVK = shadowversebydmod.Scripts.Cards.CardKeywords.ShadowverseByd;

namespace Sts2Headless;

// CI[4] describes the operation on A. It is neither a score nor a new action.
// All comparisons are local to this decision. No simulated combat, random
// loss, future reward, or sampled target is part of an enchantment preview.
internal static class Enchant35
{
    internal const int Enchant = 1, Remove = 2, Transform = 3;

    internal static int Purpose(SelectInfo? info) => info?.Intent switch
    {
        Intent33.Enchant => Enchant,
        Intent33.Remove => Remove,
        Intent33.Transform => Transform,
        _ => 0
    };

    internal static string? Event => RunSession.State?.CurrentRoom is EventRoom room
        ? room.CanonicalEvent.GetType().Name : null;

    // Mirror the card-local portion of CardCmd.Enchant. Never call the
    // command: it can write map history. The original and any prior stack
    // must remain untouched even on a cancelled or multi-pick grid.
    internal static CardModel Preview(CardModel original, SelectInfo info, string? source)
    {
        var effect = info.Enchantment ?? throw new InvalidOperationException("Missing enchantment");
        var copy = (CardModel)original.ClonePreservingMutability();
        if (ReferenceEquals(copy, original) || !copy.IsMutable ||
            copy.Enchantment is { } prior && ReferenceEquals(prior, original.Enchantment))
            throw new InvalidOperationException("Aliased deck preview");
        void Upgrade()
        {
            if (!copy.IsUpgradable || (source == "WhiteCrucible" && copy.IsUpgraded)) return;
            copy.UpgradeInternal(silent: true);
            copy.FinalizeUpgradeInternal();
        }
        // HOLD_FAST and ENGRAVE_TRAJECTORY upgrade first. UNDYING_BONE
        // and TEMPER_WRIST enchant first. None of these use a random upgrade.
        bool before = info.UpgradeAfter && source is "ClovenDiceCup" or "DeadTriggerCorridor";
        if (before) Upgrade();
        if (copy.Enchantment == null)
        {
            var detached = effect.IsMutable
                ? (EnchantmentModel)effect.ClonePreservingMutability() : effect.ToMutable();
            copy.EnchantInternal(detached, info.Amount);
            detached.ModifyCard();
        }
        else
        {
            if (copy.Enchantment.GetType() != effect.GetType())
                throw new InvalidOperationException("Conflicting enchantment");
            copy.Enchantment.Amount += info.Amount;
        }
        copy.FinalizeUpgradeInternal();
        if (info.UpgradeAfter && !before) Upgrade();
        return copy;
    }

    // Conditional local cost given a public base cost. Pulse/Imposing are
    // odd-combo modifiers in this build. Neither affects X. Titania replaces
    // the Pulse discount, and each local hook clamps at zero.
    internal static int Cost(CardModel card, bool odd, bool titania, bool held)
    {
        if (card.EnergyCost.CostsX) return 0;
        int cost = Math.Max(0, card.EnergyCost.GetWithModifiers(CostModifiers.Local));
        if (card.Enchantment is shadowversebydmod.Scripts.Enchants.Free) return 0;
        if (held && card.Enchantment is SlumberingEssence) cost = Math.Max(0, cost - 1);
        if (!odd) return cost;
        var keys = card.GetKeywordsWithSources(KeywordSources.Local);
        bool pulse = keys.Contains(SVK.Pulse), imposing = keys.Contains(SVK.Imposing);
        if (pulse && imposing)
        {
            // The native keyword generally runs before the enchantment.
            // Use the actual bound capability order rather than guessing.
            foreach (var hook in card.Capabilities().Capabilities<ComboParityCostCapability>())
            {
                if (hook is PulseCapability) cost = Math.Max(0, cost - (titania ? 2 : 1));
                else if (hook is ImposingCapability) ++cost;
            }
            return cost;
        }
        if (pulse) cost = Math.Max(0, cost - (titania ? 2 : 1));
        if (imposing) ++cost;
        return cost;
    }
}

public sealed partial class Observation
{
    void Selection35(Choice ch, int a, int b)
    {
        if (ch.Kind != ActionKind.SelectCard || ch.A is not CardModel first ||
            _sel?.Info is not { } info) return;
        int purpose = Enchant35.Purpose(info);
        if (purpose == 0) return;
        CI[^1] = purpose;
        if (purpose != Enchant35.Enchant) return;
        if (a < 0 || b < 0 || ch.B is not CardModel last || last.Enchantment is not { } effect ||
            TI[b * TokInts + 3] != _previewPrompt33 || _previewPrompt33 <= 0 ||
            TI[b * TokInts + 4] != TI[_previewPrompt33 * TokInts + 4])
            throw new InvalidOperationException("Unlinked enchantment comparison");
        int at = CF.Count - CandFeats29;
        int Delta(bool odd = false, bool titania = false, bool held = false) =>
            Enchant35.Cost(last, odd, titania, held) - Enchant35.Cost(first, odd, titania, held);
        int oldPlays = 1 + first.GetEnchantedReplayCount();
        int newPlays = 1 + last.GetEnchantedReplayCount();
        CF[at] = Delta();
        CF[at + 1] = Delta(odd: true);
        CF[at + 2] = Delta(odd: true, titania: true);
        CF[at + 3] = Delta(held: true);
        for (int j = 0; j < 2; ++j)
        {
            // Differences on the same public damage/block bases as Cards.cs.
            // The replay product is a nominal base, never predicted enemy HP.
            float from = TF[a * TokFeats29 + 16 + j], to = TF[b * TokFeats29 + 16 + j];
            CF[at + 4 + j] = to - from;
            CF[at + 6 + j] = newPlays * to - oldPlays * from;
        }
        CF[at + 8] = newPlays - oldPlays;
        int gained = effect.Amount - (first.Enchantment?.Amount ?? 0);
        CF[at + 9] = effect is Sown ? gained : 0;
        CF[at + 10] = effect is Swift ? gained : 0;
        CF[at + 11] = first.Enchantment == null &&
            effect is WingedRevenantEnchantment or ElvenTrapperFairySnare ? 1 : 0;
        // First-play cost after the refund. Still require the up-front
        // amount (on B) to play the card; refund is not a discount.
        if (!last.EnergyCost.CostsX)
        {
            int refund = effect is Sown ? effect.Amount : 0;
            CF[at + 12] = Enchant35.Cost(last, false, false, false) - refund;
            CF[at + 13] = Enchant35.Cost(last, true, false, false) - refund;
        }
        // Keep the learned public deck counts and Unkilling facts at 14..19.
    }
}
