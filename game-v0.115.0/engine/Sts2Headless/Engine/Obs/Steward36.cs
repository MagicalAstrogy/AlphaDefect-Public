using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using shadowversebydmod.Scripts.Cards.CardCraft.Elfin;

namespace Sts2Headless;

// Public card-local facts only. This code is not on the resolution path.
// Never call Draw/Exhaust or enumerate the draw pile to build a preview.
public sealed partial class Observation
{
    // Destroy consumes discards *before* Draw can reshuffle. In particular
    // exhausting more can reduce the available direct draw. Ignore unrelated
    // triggers, unknown future card order and the pending card itself.
    static int StewardAvailable36(SaplingSteward source, PlayerCombatState pcs, int destroyed)
    {
        int pool = pcs.DrawPile.Cards.Count + pcs.DiscardPile.Cards.Count - destroyed;
        int requested = source.DynamicVars.Cards.IntValue * destroyed;
        return Math.Clamp(requested, 0, Math.Max(0, pool));
    }

    void StewardCard36(SaplingSteward card, CardModel original, PlayerCombatState? pcs, bool inHand)
    {
        // C32 marker -3. The old multiplier, cap, uses and one-time bonus
        // stay in slots 7, 8, 28 and 29. 23 is a printed bound, not income.
        int limit = card.DynamicVars[SaplingSteward.DestroyCountVar].IntValue;
        _y[0] = -3;
        _y[1] = limit * card.DynamicVars.Cards.IntValue;
        // Projected evolution uses the location of the real card. Rewards,
        // static deck records and cards not yet drawn have no live offer.
        if (pcs == null || !(inHand || original.Pile?.Type is PileType.Hand or PileType.Play)) return;
        int cap = Math.Min(limit, pcs.DiscardPile.Cards.Count);
        _y[2] = cap;
        if (cap <= 0 || !CanDraw(original.Owner.Creature.CombatState!, original.Owner)) return;
        int room = Math.Max(0, MaxHandSize(original.Owner) - OthersInHand(pcs, original));
        for (int n = 1; n <= Math.Min(3, cap); ++n)
            _y[2 + n] = Math.Min(room, StewardAvailable36(card, pcs, n));
    }

    bool StewardCommit36(Choice choice, Player me, out Gain29 gain, out int consumed)
    {
        gain = default;
        consumed = 0;
        if (_sel?.Info?.Sapling is not { } source || !ReferenceEquals(source.Owner, me) ||
            me.PlayerCombatState is not { } pcs) return false;
        int n = _selPending?.Count ?? 0;
        int max = Math.Min(_sel.Max, _sel.Options.Count);
        if (choice.Kind == ActionKind.SelectCard)
        {
            if (choice.A is not CardModel target || !ReferenceEquals(target.Pile, pcs.DiscardPile))
                return false;
            if (++n != max) return false; // More clicks are optional until auto-commit.
        }
        else if (choice.Kind != ActionKind.ConfirmSelection) return false;
        if (n <= 0 || n > max || n > pcs.DiscardPile.Cards.Count) return false;
        consumed = n;
        // CandGains29 applies the current draw restrictions and hand cap
        // and tracks reshuffling and risk. Choosing zero awards no draw.
        gain = new Gain29(0, StewardAvailable36(source, pcs, n), 0);
        return true;
    }
}
